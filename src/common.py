"""Shared config, data, and path helpers for the GNN + quantum classifier baseline."""
from __future__ import annotations

import os
import random
from typing import Dict, Iterable, Tuple

import numpy as np
import torch
import yaml
from torch_geometric.data import Data
from torch_geometric.datasets import Planetoid
from torch_geometric.transforms import NormalizeFeatures
from torch_geometric.utils import degree

DATASET_NAMES = {"cora": "Cora", "citeseer": "CiteSeer"}


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)["experiment"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_dataset(cfg: Dict, name: str) -> Tuple[Data, int]:
    """Load a Planetoid dataset with its public train/val/test masks."""
    dcfg = cfg["data"]
    transform = NormalizeFeatures() if bool(dcfg.get("normalize_features", True)) else None
    ds = Planetoid(str(dcfg["root"]), DATASET_NAMES[name], split="public", transform=transform)
    data = ds[0]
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
