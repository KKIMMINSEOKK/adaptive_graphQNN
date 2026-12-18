"""Train GNN/MLP + quantum/classical node classifiers on Planetoid public splits.

Full-batch training: the encoder runs on the whole graph, the readout only on
the nodes whose predictions are needed. Validation accuracy selects the
checkpoint (first checkpoint kept on exact tie); the test partition is never
used for selection. Analytic (shots=None) probabilities are saved for later
finite-shot evaluation.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

from .common import (DATASETS, jobs, limit_threads, load_config, load_dataset, model_cfg, model_dir, set_seed,
                     split_indices)
from .models import build_model


@torch.no_grad()
def predict(model, x: torch.Tensor, edge_index: torch.Tensor, idx: torch.Tensor) -> np.ndarray:
    model.eval()
    return torch.exp(model(x, edge_index, idx)).cpu().numpy().astype(np.float64)


def train_one(cfg: Dict, dataset: str, encoder: str, classifier: str, seed: int, overwrite: bool = False) -> None:
    odir = model_dir(cfg, dataset, encoder, classifier, seed)
    weights_path = os.path.join(odir, "model.pt")
    outputs_path = os.path.join(odir, "analytic_outputs.npz")
    tag = f"{dataset} {encoder}+{classifier} seed={seed}"
    if os.path.exists(weights_path) and os.path.exists(outputs_path) and not overwrite:
        print(f"[train] Skip existing {tag}")
        return
    os.makedirs(odir, exist_ok=True)

    data, n_classes = load_dataset(cfg, dataset, seed)
    idx = split_indices(data)
    y = data.y

    mcfg = model_cfg(cfg, dataset)
    set_seed(seed)
    model = build_model(cfg, data.num_features, n_classes, encoder, classifier, dataset)
    # model.device: "auto" (cuda if available), "cuda" or "cpu"; default.qubit +
    # backprop then simulates the broadcasted statevectors on that device.
    dev = str(mcfg.get("device", "auto"))
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if dev == "auto" else dev)
    model = model.to(device)
    x, edge_index = data.x.to(device), data.edge_index.to(device)
    idx_d = {k: v.to(device) for k, v in idx.items()}
    y_train = y[idx["train"]].to(device)
    # L2 on encoder only by default: decaying PQC rotation angles toward 0 is not
    # a meaningful complexity penalty.
    wd = float(mcfg["weight_decay"])
    if str(mcfg.get("weight_decay_scope", "encoder")) == "encoder":
        enc_ids = {id(p) for p in model.encoder.parameters()}
        groups = [
            {"params": list(model.encoder.parameters()), "weight_decay": wd},
            {"params": [p for p in model.parameters() if id(p) not in enc_ids], "weight_decay": 0.0},
        ]
    else:
        groups = [{"params": list(model.parameters()), "weight_decay": wd}]
    opt = torch.optim.Adam(groups, lr=float(mcfg["lr"]))
    grad_clip = float(mcfg.get("grad_clip_norm", 0.0))
    epochs = int(mcfg["epochs"])
    patience = int(mcfg.get("patience", epochs))

    best_acc, best_epoch, best_state = -np.inf, 0, None
    best_loss, last_improve = np.inf, 0
    history = []
    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        opt.zero_grad(set_to_none=True)
        lp = model(x, edge_index, idx_d["train"])
        loss = F.nll_loss(lp, y_train)
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()

        pva = predict(model, x, edge_index, idx_d["val"])
        val_acc = float(accuracy_score(y[idx["val"]].numpy(), pva.argmax(1)))
        val_loss = float(F.nll_loss(torch.log(torch.tensor(pva).clamp_min(1e-12)), y[idx["val"]]).item())
        dt = time.perf_counter() - t0
        history.append({"epoch": ep, "train_loss": float(loss.item()), "val_loss": val_loss, "val_acc": val_acc, "time_sec": dt})
        if ep == 1 or ep % 10 == 0:
            print(f"[train] {tag} ep={ep:03d}/{epochs} loss={loss.item():.4f} val_acc={val_acc:.4f} time={dt:.2f}s")
        # Checkpoint selection uses validation accuracy only. Early stopping waits
        # until neither validation accuracy nor validation loss has improved for
        # `patience` epochs, so a lucky majority-class epoch cannot end training.
        if val_acc > best_acc:
            best_acc, best_epoch = val_acc, ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            last_improve = ep
        if val_loss < best_loss:
            best_loss, last_improve = val_loss, ep
        if ep - last_improve >= patience:
            print(f"[train] {tag} early stop at ep={ep} (best ep={best_epoch})")
            break

    if best_state is None:
        raise RuntimeError("No checkpoint selected")
    model.load_state_dict(best_state)
    torch.save(best_state, weights_path)

    pva = predict(model, x, edge_index, idx_d["val"])
    pte = predict(model, x, edge_index, idx_d["test"])
    yva, yte = y[idx["val"]].numpy(), y[idx["test"]].numpy()
    deg = data.node_degree.numpy()
    np.savez(
        outputs_path,
        p_val=pva, y_val=yva, val_idx=idx["val"].numpy(), deg_val=deg[idx["val"].numpy()],
        p_test=pte, y_test=yte, test_idx=idx["test"].numpy(), deg_test=deg[idx["test"].numpy()],
    )
    info = model.model_info()
    info.update({
        "dataset": dataset,
        "seed": seed,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "best_val_acc": float(best_acc),
        "n_train": int(len(idx["train"])), "n_val": int(len(idx["val"])), "n_test": int(len(idx["test"])),
        "test_acc_analytic": float(accuracy_score(yte, pte.argmax(1))),
        "test_macro_f1_analytic": float(f1_score(yte, pte.argmax(1), average="macro")),
        "train_time_sec": float(sum(h["time_sec"] for h in history)),
        "test_not_used_for_selection": True,
    })
    with open(os.path.join(odir, "model_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    with open(os.path.join(odir, "train_history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"[train] Saved {tag}: best_val_acc={best_acc:.4f} (ep {best_epoch}), test_acc={info['test_acc_analytic']:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/planb_gcn.yaml")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--dataset", choices=sorted(DATASETS))
    ap.add_argument("--encoder", choices=["gcn", "sage", "mlp"])
    ap.add_argument("--classifier", choices=["quantum", "classical"])
    ap.add_argument("--seed", type=int)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    limit_threads()
    if args.all:
        for dataset, encoder, classifier, seed in jobs(cfg):
            train_one(cfg, dataset, encoder, classifier, seed, overwrite=args.overwrite)
    else:
        if None in (args.dataset, args.encoder, args.classifier, args.seed):
            raise SystemExit("Use --all or provide --dataset, --encoder, --classifier and --seed")
        train_one(cfg, args.dataset, args.encoder, args.classifier, int(args.seed), overwrite=args.overwrite)


if __name__ == "__main__":
    main()
