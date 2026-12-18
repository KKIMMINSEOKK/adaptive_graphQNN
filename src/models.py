"""
GNN + variational quantum classifier for node classification.

Hybrid structure (adapted from AdaptiveShot_HybridQAD_Framework/src/qnn_model.py):
  node features + graph
    -> encoder (GCN, GraphSAGE, or a graph-free MLP control) -> angles = tanh(.) * angle_scale
    -> PQC: RY encoding + n_layers x (Rot on every wire, CNOT chain)
    -> readout: <Z_i> on wires 0..C-1, or the Z-basis distribution of the last
       ceil(log2 C) wires when C > n_qubits
    -> classical head (Linear -> GELU -> Linear) -> log_softmax

The readout is a function of the Z-basis distribution of the measured wires, so
finite-shot inference samples that distribution and feeds the re-estimated readout
features to the same head.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pennylane as qml
import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, SAGEConv

from .common import model_cfg


class GCNEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int, dropout: float) -> None:
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden)
        self.conv2 = GCNConv(hidden, out_dim)
        self.dropout = float(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)


class SAGEEncoder(nn.Module):
    """2-layer GraphSAGE (mean aggregation, separate root weight). Keeping the
    node's own representation apart from its neighbors' mean is the standard
    baseline for heterophilous graphs, where GCN averaging blurs the node."""

    def __init__(self, in_dim: int, hidden: int, out_dim: int, dropout: float) -> None:
        super().__init__()
        self.conv1 = SAGEConv(in_dim, hidden)
        self.conv2 = SAGEConv(hidden, out_dim)
        self.dropout = float(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)


class MLPEncoder(nn.Module):
    """Same depth/width as GCNEncoder but ignores edges (no-graph control)."""

    def __init__(self, in_dim: int, hidden: int, out_dim: int, dropout: float) -> None:
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden)
        self.lin2 = nn.Linear(hidden, out_dim)
        self.dropout = float(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.lin1(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.lin2(x)


def make_pl_device(n_wires: int, preferred: str = "auto"):
    """Use the requested PennyLane device; "auto" prefers lightning.gpu, then
    lightning.qubit, then default.qubit (same order as the source repository)."""
    names = ("lightning.gpu", "lightning.qubit", "default.qubit") if preferred == "auto" else (preferred,)
    errors = {}
    for name in names:
        try:
            return qml.device(name, wires=n_wires), name
        except (ImportError, RuntimeError, ValueError, qml.exceptions.DeviceError) as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"
    raise RuntimeError(f"Unable to initialize a PennyLane device for {n_wires} wires: {errors}")


def apply_ansatz(angles, weights, n_qubits: int, n_layers: int) -> None:
    """RY angle encoding + n_layers x (Rot on every wire, CNOT chain)."""
    for i in range(n_qubits):
        qml.RY(angles[..., i], wires=i)
    for l in range(n_layers):
        for i in range(n_qubits):
            qml.Rot(weights[l, i, 0], weights[l, i, 1], weights[l, i, 2], wires=i)
        for i in range(n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])


def basis_wires(n_qubits: int, n_classes: int) -> List[int]:
    """Last ceil(log2 C) wires: with the 0 -> n-1 CNOT chain these have the widest
    backward light cone (the last wire depends on every input angle)."""
    k = max(1, int(np.ceil(np.log2(n_classes))))
    return list(range(n_qubits - k, n_qubits))


class QuantumReadout(nn.Module):
    """PQC readout.

    mode="zexp" : <Z_i> on wires 0..C-1 -> C features (2^C measurement outcomes)
    mode="basis": Z-basis probabilities of the last ceil(log2 C) wires -> 2^k
                  features; class c corresponds to basis state |c> (2^k outcomes)
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int,
        n_classes: int,
        pl_device: str = "default.qubit",
        diff_method: str = "backprop",
        mode: str = "zexp",
    ) -> None:
        super().__init__()
        self.n_qubits, self.n_layers, self.n_classes = int(n_qubits), int(n_layers), int(n_classes)
        self.mode = str(mode).lower()
        if self.mode == "zexp" and n_classes > n_qubits:
            raise ValueError(f"zexp readout needs n_qubits={n_qubits} >= n_classes={n_classes}")
        if self.mode == "basis" and int(np.ceil(np.log2(n_classes))) > n_qubits:
            raise ValueError(f"basis readout needs n_qubits={n_qubits} >= ceil(log2 {n_classes})")
        if self.mode == "zexp":
            self.measured_wires = list(range(self.n_classes))
            self.n_features = self.n_classes
        elif self.mode == "basis":
            self.measured_wires = basis_wires(self.n_qubits, self.n_classes)
            self.n_features = 2 ** len(self.measured_wires)
        else:
            raise ValueError(f"Unknown readout mode: {mode}")
        dev, self.pl_device_name = make_pl_device(self.n_qubits, str(pl_device))
        self.diff_method = str(diff_method).lower().strip()

        def circuit(inputs, weights):
            apply_ansatz(inputs, weights, self.n_qubits, self.n_layers)
            if self.mode == "basis":
                return qml.probs(wires=self.measured_wires)
            return [qml.expval(qml.PauliZ(wires=i)) for i in self.measured_wires]

        qnode = qml.QNode(circuit, dev, interface="torch", diff_method=self.diff_method)
        self.qlayer = qml.qnn.TorchLayer(qnode, {"weights": (self.n_layers, self.n_qubits, 3)})

        # Map a Z-basis distribution over measured_wires (MSB = first measured wire)
        # to readout features: Z eigenvalues for zexp, identity for basis.
        k = len(self.measured_wires)
        b = np.arange(2 ** k)[:, None]
        bits = (b >> (k - 1 - np.arange(k))[None, :]) & 1
        self.signs = (1 - 2 * bits).astype(np.float64)

    @property
    def weights(self) -> torch.Tensor:
        return self.qlayer.weights

    def features_from_distribution(self, dist: np.ndarray) -> np.ndarray:
        """Readout features from an exact or empirical distribution over measured wires."""
        return dist @ self.signs if self.mode == "zexp" else dist

    def _normalize_shape(self, raw: torch.Tensor, B: int) -> torch.Tensor:
        """Coerce TorchLayer output to (B, k) across PennyLane shape conventions."""
        k = self.n_features
        if raw.dim() == 3 and raw.shape[0] == k and raw.shape[1] == B:
            return raw.squeeze(-1).transpose(0, 1)
        if raw.dim() == 3 and raw.shape[0] == B and raw.shape[1] == k:
            return raw.squeeze(-1)
        if raw.dim() == 2 and raw.shape == (k, B) and k != B:
            return raw.transpose(0, 1)
        if raw.dim() == 2 and raw.shape == (B, k):
            return raw
        if raw.numel() == B * k:
            return raw.reshape(B, k)
        raise RuntimeError(f"Unexpected TorchLayer output shape {tuple(raw.shape)}; expected (B={B}, k={k}).")

    def forward(self, angles: torch.Tensor) -> torch.Tensor:
        # default.qubit allocates its initial state with torch's default device;
        # make that the inputs' device so GPU inputs simulate on the GPU.
        with torch.device(angles.device):
            raw = self.qlayer(angles)
        return self._normalize_shape(raw, int(angles.shape[0])).to(angles.dtype)


class GraphQNN(nn.Module):
    def __init__(
        self,
        in_dim: int,
        n_classes: int,
        encoder: str = "gcn",
        hidden: int = 64,
        dropout: float = 0.5,
        n_qubits: int = 8,
        n_layers: int = 2,
        angle_scale: float = float(np.pi),
        head_hidden: int = 32,
        pl_device: str = "default.qubit",
        diff_method: str = "backprop",
        readout: str = "zexp",
    ) -> None:
        super().__init__()
        self.encoder_type = str(encoder).lower()
        self.in_dim, self.n_classes = int(in_dim), int(n_classes)
        self.n_qubits, self.n_layers = int(n_qubits), int(n_layers)
        self.angle_scale = float(angle_scale)

        enc_cls = {"gcn": GCNEncoder, "sage": SAGEEncoder, "mlp": MLPEncoder}[self.encoder_type]
        self.encoder = enc_cls(self.in_dim, int(hidden), self.n_qubits, float(dropout))

        self.readout = QuantumReadout(self.n_qubits, self.n_layers, self.n_classes, pl_device, diff_method, readout)
        self.head = nn.Sequential(
            nn.Linear(self.readout.n_features, int(head_hidden)),
            nn.GELU(),
            nn.Linear(int(head_hidden), self.n_classes),
        )

    def angles(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Angles for ALL nodes (message passing needs the full graph)."""
        return torch.tanh(self.encoder(x, edge_index)) * self.angle_scale

    def head_log_probs(self, measurements: torch.Tensor) -> torch.Tensor:
        return F.log_softmax(self.head(measurements), dim=1)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, idx: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Log-probabilities for nodes in idx (all nodes if None).

        The readout only runs on idx, so the PQC is never simulated for nodes
        whose predictions are not needed.
        """
        a = self.angles(x, edge_index)
        if idx is not None:
            a = a[idx]
        return self.head_log_probs(self.readout(a))

    def model_info(self) -> Dict[str, Any]:
        def n_params(m: nn.Module) -> int:
            return int(sum(p.numel() for p in m.parameters() if p.requires_grad))

        return {
            "encoder": self.encoder_type,
            "in_dim": self.in_dim,
            "n_classes": self.n_classes,
            "n_qubits": self.n_qubits,
            "n_layers": self.n_layers,
            "n_ry_enc": self.n_qubits,
            "n_rot": self.n_layers * self.n_qubits,
            "n_cnot": self.n_layers * max(self.n_qubits - 1, 0),
            "readout": self.readout.mode,
            "measured_wires": self.readout.measured_wires,
            "n_outcomes": 2 ** len(self.readout.measured_wires),
            "pl_device": self.readout.pl_device_name,
            "diff_method": self.readout.diff_method,
            "params_total": n_params(self),
            "params_encoder": n_params(self.encoder),
            "params_readout": n_params(self.readout),
            "params_head": n_params(self.head),
        }


def build_model(cfg: Dict, in_dim: int, n_classes: int, encoder: str, dataset: Optional[str] = None) -> GraphQNN:
    m = model_cfg(cfg, dataset) if dataset is not None else cfg["model"]
    return GraphQNN(
        in_dim=in_dim,
        n_classes=n_classes,
        encoder=encoder,
        hidden=int(m.get("hidden", 64)),
        dropout=float(m.get("dropout", 0.5)),
        n_qubits=int(m["n_qubits"]),
        n_layers=int(m["n_layers"]),
        angle_scale=float(m.get("angle_scale", np.pi)),
        head_hidden=int(m.get("head_hidden", 32)),
        pl_device=str(m.get("pl_device", "default.qubit")),
        diff_method=str(m.get("diff_method", "backprop")),
        readout=str(m.get("readout", "zexp")),
    )
