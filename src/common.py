"""Shared config, data, and path helpers for the GNN + quantum classifier baseline."""
from __future__ import annotations

import os
import random
from typing import Dict, Iterable, Tuple

import numpy as np
import torch
import yaml
from torch_geometric.data import Data
from torch_geometric.datasets import Actor, HeterophilousGraphDataset, Planetoid
from torch_geometric.transforms import NormalizeFeatures
from torch_geometric.utils import degree

# name -> loader(root, transform). Planetoid uses its single public split; the
# heterophilous benchmarks ship 10 fixed splits (masks of shape (N, 10)).
DATASETS = {
    "cora": lambda root, t: Planetoid(root, "Cora", split="public", transform=t),
    "citeseer": lambda root, t: Planetoid(root, "CiteSeer", split="public", transform=t),
    "actor": lambda root, t: Actor(os.path.join(root, "Actor"), transform=t),
    "amazon_ratings": lambda root, t: HeterophilousGraphDataset(root, "Amazon-ratings", transform=t),
}
# Controlled homophily: Cora with p% of its undirected edges rewired (same split,
# features and labels). name -> (base dataset, rewired fraction).
REWIRED = {f"cora_rw{p}": ("cora", p / 100) for p in (25, 50, 75, 100)}
DATASETS.update({name: DATASETS[base] for name, (base, _) in REWIRED.items()})


def rewire_edges(edge_index: torch.Tensor, frac: float, seed: int) -> torch.Tensor:
    """Degree-preserving random rewiring of a fraction of undirected edges.

    The endpoints ("stubs") of the selected edges are shuffled and re-paired;
    self-loops and duplicate edges produced by the re-pairing are dropped.
    """
    u, v = edge_index.numpy()
    keep = u < v
    u, v = u[keep], v[keep]
    rng = np.random.default_rng(seed)
    sel = rng.random(len(u)) < frac
    stubs = rng.permutation(np.concatenate([u[sel], v[sel]]))
    nu, nv = stubs[: sel.sum()], stubs[sel.sum():]
    a = np.concatenate([u[~sel], nu])
    b = np.concatenate([v[~sel], nv])
    ok = a != b
    pairs = np.unique(np.stack([np.minimum(a[ok], b[ok]), np.maximum(a[ok], b[ok])]), axis=1)
    return torch.as_tensor(np.concatenate([pairs, pairs[::-1]], axis=1), dtype=torch.long)


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)["experiment"]


def limit_threads() -> int:
    """Cap torch and BLAS threads per process (env GQNN_THREADS, default 1).

    The run scripts parallelize over processes; keep processes x threads within
    the CPU budget of the shared machine.
    """
    from threadpoolctl import threadpool_limits

    n = max(1, int(os.environ.get("GQNN_THREADS", "1")))
    torch.set_num_threads(n)
    threadpool_limits(n)
    return n


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def model_cfg(cfg: Dict, dataset: str) -> Dict:
    """cfg["model"] with optional per-dataset overrides (model.per_dataset.<name>)."""
    m = {k: v for k, v in cfg["model"].items() if k != "per_dataset"}
    m.update((cfg["model"].get("per_dataset") or {}).get(dataset, {}))
    return m


def load_dataset(cfg: Dict, name: str, seed: int = 0) -> Tuple[Data, int]:
    """Load a dataset with its official train/val/test masks.

    Datasets with several fixed splits use split `seed % n_splits`, so training
    seed s is paired with official split s.
    """
    dcfg = cfg["data"]
    transform = NormalizeFeatures() if bool(dcfg.get("normalize_features", True)) else None
    ds = DATASETS[name](str(dcfg["root"]), transform)
    data = ds[0]
    if name in REWIRED:
        frac = REWIRED[name][1]
        data.edge_index = rewire_edges(data.edge_index, frac, seed=2026 + int(round(frac * 100)))
    if data.train_mask.dim() == 2:
        split = int(seed) % data.train_mask.size(1)
        for key in ("train_mask", "val_mask", "test_mask"):
            data[key] = data[key][:, split]
    data.node_degree = degree(data.edge_index[1], num_nodes=data.num_nodes)
    return data, int(ds.num_classes)


def split_indices(data: Data) -> Dict[str, torch.Tensor]:
    return {
        "train": data.train_mask.nonzero(as_tuple=True)[0],
        "val": data.val_mask.nonzero(as_tuple=True)[0],
        "test": data.test_mask.nonzero(as_tuple=True)[0],
    }


def run_name(encoder: str, classifier: str) -> str:
    return f"{encoder}_{classifier}"


def model_dir(cfg: Dict, dataset: str, encoder: str, classifier: str, seed: int) -> str:
    return os.path.join(str(cfg["model"]["output_dir"]), dataset, run_name(encoder, classifier), f"seed_{seed}")


def shots_dir(cfg: Dict, dataset: str, encoder: str, seed: int) -> str:
    return os.path.join(str(cfg["finite_shots"]["output_dir"]), dataset, run_name(encoder, "quantum"), f"seed_{seed}")


def jobs(cfg: Dict, classifiers: Iterable[str] | None = None) -> Iterable[Tuple[str, str, str, int]]:
    rcfg = cfg["runs"]
    for dataset in cfg["data"]["datasets"]:
        for encoder in rcfg["encoders"]:
            for classifier in (classifiers if classifiers is not None else rcfg["classifiers"]):
                for seed in rcfg["seeds"]:
                    yield str(dataset).lower(), str(encoder).lower(), str(classifier).lower(), int(seed)
