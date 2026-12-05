"""Federated data for AEGIS-FL (TDSC): six datasets, N-client partitions, train/val/test.

Datasets:
  ciciot2023  CICIoT2023 IoT IDS, 8 classes, 39 features
  edgeiiot    Edge-IIoTset IIoT IDS, 15 classes, 65 features
  sensit      SensIT vehicle, 3 classes, 100 features
  fmnist      Fashion-MNIST, 10 classes, 28x28
  femnist     FEMNIST (LEAF), 62 classes, natural writer split
  cifar10     CIFAR-10, 10 classes, 32x32x3

Self-contained: inlines data loading and Dirichlet partitioning (no core dependency).
"""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Paths (self-contained: relative to this code directory)
# ---------------------------------------------------------------------------
_CODE = Path(__file__).resolve().parent.parent
_REPO = _CODE.parents[2]
_DATA = _REPO / "data"
_RAW = _DATA / "raw"
_PROCESSED = _DATA / "processed"
_PARTITIONS = _DATA / "partitions"

TABULAR = ("ciciot2023", "edgeiiot", "sensit")
IMAGE = ("fmnist", "femnist", "cifar10")
DATASETS = TABULAR + IMAGE
BACKDOOR_TARGET = {"ciciot2023": "Benign", "edgeiiot": "Normal", "sensit": "noise"}


# ---------------------------------------------------------------------------
# Dirichlet partition (inlined from core.data.partition)
# ---------------------------------------------------------------------------
def _dirichlet_balanced(y, n_clients, alpha, rng):
    n, C = len(y), int(y.max()) + 1
    pools = [list(rng.permutation(np.flatnonzero(y == c))) for c in range(C)]
    remaining = np.array([len(p) for p in pools], dtype=np.int64)
    quota = np.full(n_clients, n // n_clients, dtype=np.int64)
    quota[: n % n_clients] += 1
    props = rng.dirichlet(alpha * np.ones(C), size=n_clients)
    out = np.full(n, -1, dtype=np.int32)
    for k in rng.permutation(n_clients):
        for _ in range(quota[k]):
            p = props[k] * (remaining > 0)
            if p.sum() <= 0:
                p = (remaining > 0).astype(float)
            c = rng.choice(C, p=p / p.sum())
            out[pools[c].pop()] = k
            remaining[c] -= 1
    return out


def _client_indices(part):
    K = int(part.max()) + 1
    order = np.argsort(part, kind="stable")
    counts = np.bincount(part[part >= 0], minlength=K)
    start = int((part < 0).sum())
    out, s = [], start
    for k in range(K):
        out.append(np.sort(order[s:s + counts[k]]))
        s += counts[k]
    return out


def _val_split(indices, frac, rng):
    train, val = [], []
    for idx in indices:
        idx = rng.permutation(idx)
        k = min(int(round(frac * len(idx))), max(len(idx) - 1, 0))
        val.append(idx[:k])
        train.append(np.sort(idx[k:]))
    return train, np.sort(np.concatenate(val)) if val else np.zeros(0, np.int64)


# ---------------------------------------------------------------------------
# Dataset loaders (inlined from core.data.loaders)
# ---------------------------------------------------------------------------
def _cifar(name):
    sub = {"cifar10": "cifar-10-batches-py", "cifar100": "cifar-100-python"}[name]
    root = _RAW / name / sub
    load = lambda p: pickle.load(open(p, "rb"), encoding="latin1")
    if name == "cifar10":
        tr = [load(root / f"data_batch_{i}") for i in range(1, 6)]
        xtr = np.concatenate([b["data"] for b in tr])
        ytr = np.concatenate([b["labels"] for b in tr])
        te = load(root / "test_batch")
        xte, yte = te["data"], te["labels"]
        C = 10
    else:
        tr, te = load(root / "train"), load(root / "test")
        xtr, ytr = tr["data"], tr["fine_labels"]
        xte, yte = te["data"], te["fine_labels"]
        C = 100
    f = lambda x: np.asarray(x, np.uint8).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return f(xtr), np.asarray(ytr, np.int64), f(xte), np.asarray(yte, np.int64), C


def _mnist_like(name):
    import torchvision
    cls = {"mnist": torchvision.datasets.MNIST,
           "fmnist": torchvision.datasets.FashionMNIST}[name]
    tr = cls(root=str(_RAW / name), train=True, download=False)
    te = cls(root=str(_RAW / name), train=False, download=False)
    return (tr.data.numpy(), tr.targets.numpy().astype(np.int64),
            te.data.numpy(), te.targets.numpy().astype(np.int64), 10)


def _load_tabular(name):
    z = np.load(_PROCESSED / f"{name}.npz", allow_pickle=False)
    return (z["x_train"], z["y_train"].astype(np.int64),
            z["x_test"], z["y_test"].astype(np.int64),
            [str(c) for c in z["class_names"]])


def _load_partition(dataset, name):
    return np.load(_PARTITIONS / dataset / f"{name}.npy")


# ---------------------------------------------------------------------------
# FedData
# ---------------------------------------------------------------------------
@dataclass
class FedData:
    name: str
    kind: str
    n_classes: int
    x_train: torch.Tensor
    y_train: torch.Tensor
    idx_table: torch.Tensor
    counts: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor
    root_idx: torch.Tensor
    x_root: torch.Tensor
    y_root: torch.Tensor
    in_shape: tuple
    target_class: int
    trig_feat: torch.Tensor | None = None
    trig_val: torch.Tensor | None = None

    def to_input(self, x: torch.Tensor) -> torch.Tensor:
        if self.kind == "tabular":
            return x
        x = x.float() / 255.0
        if x.shape[-1] == 3:
            x = x.movedim(-1, -3)
        else:
            x = x.unsqueeze(-3)
        return (x - 0.5) / 0.25


def load_fed(name, n_clients=500, n_part=500, alpha=0.5, val_frac=0.1,
             root_size=500, val_max=5000, device="cuda", seed=0,
             smoke=False) -> FedData:
    rng = np.random.default_rng(1000 + seed)
    if name in TABULAR:
        xtr, ytr, xte, yte, names = _load_tabular(name)
        C = len(names)
        target = names.index(BACKDOOR_TARGET[name])
        part = _load_partition(name, f"alpha_{alpha}_n_{n_part}")
        kind = "tabular"
    else:
        if name in ("cifar10", "cifar100"):
            xtr, ytr, xte, yte, C = _cifar(name)
        elif name in ("mnist", "fmnist"):
            xtr, ytr, xte, yte, C = _mnist_like(name)
        elif name == "femnist":
            z = np.load(_PROCESSED / "femnist" / "femnist.npz")
            meta = json.loads((_PROCESSED / "femnist" / "meta.json").read_text())
            xtr, ytr = z["x_train"], z["y_train"]
            xte, yte = z["x_test"], z["y_test"]
            C = meta["n_classes"]
        else:
            raise ValueError(name)
        target = 0
        kind = "image"
        if name == "femnist":
            part = _load_partition(name, f"natural_n_{n_part}")
            wtr = np.load(_PROCESSED / "femnist" / "femnist.npz")["writer_train"]
            wte = np.load(_PROCESSED / "femnist" / "femnist.npz")["writer_test"]
            chosen = np.unique(wtr[part >= 0])
            keep = np.isin(wte, chosen)
            xte, yte = xte[keep], yte[keep]
        else:
            part = _load_partition(name, f"alpha_{alpha}_n_{n_part}")
    if smoke:
        part = np.where(part < n_clients, part, -1)
    idx = _client_indices(part)[:n_clients]
    train_idx, val_pool = _val_split(idx, val_frac, rng)
    val_pool = rng.permutation(val_pool)
    root, val = val_pool[:root_size], val_pool[root_size:root_size + val_max]
    max_n = max(len(i) for i in train_idx)
    table = np.zeros((len(train_idx), max_n), np.int64)
    for k, i in enumerate(train_idx):
        table[k, :len(i)] = i
        table[k, len(i):] = i[0] if len(i) else 0
    dev = torch.device(device)
    T = lambda a: torch.as_tensor(np.ascontiguousarray(a), device=dev)
    fd = FedData(name, kind, C, T(xtr), T(ytr), T(table),
                 T([len(i) for i in train_idx]),
                 T(xtr[val]), T(ytr[val]), T(xte), T(yte),
                 T(root), T(xtr[root]), T(ytr[root]),
                 in_shape=(), target_class=target)
    fd.in_shape = tuple(fd.to_input(fd.x_train[:1]).shape[1:])
    if kind == "tabular":
        F = xtr.shape[1]
        feats = np.random.default_rng(7).choice(F, 8, replace=False).reshape(4, 2)
        fd.trig_feat = T(feats)
        fd.trig_val = T(xtr.max(0)[feats].astype(np.float32))
    return fd


def stamp_trigger(fd: FedData, x: torch.Tensor,
                  part: torch.Tensor | int | None,
                  sel: torch.Tensor | None = None):
    lead = x.shape[: x.dim() - len(fd.in_shape)]
    if fd.kind == "image":
        H, W = fd.in_shape[-2:]
        masks = torch.zeros(5, H, W, dtype=torch.bool, device=x.device)
        for k in range(4):
            r, c = 1 + (k // 2) * 2, 1 + (k % 2) * 5
            masks[k, r, c:c + 4] = True
        masks[4] = masks[:4].any(0)
        if part is None:
            m = masks[4].expand(*lead, H, W)
        else:
            m = masks[torch.as_tensor(part, device=x.device).expand(lead)]
        m = m.unsqueeze(-3).expand(*lead, *fd.in_shape)
        val = torch.full_like(x, 2.0)
    else:
        F = fd.in_shape[0]
        masks = torch.zeros(5, F, dtype=torch.bool, device=x.device)
        vals = torch.zeros(F, device=x.device)
        for k in range(4):
            masks[k, fd.trig_feat[k]] = True
            vals[fd.trig_feat[k]] = fd.trig_val[k]
        masks[4] = masks[:4].any(0)
        m = (masks[4].expand(*lead, F) if part is None
             else masks[torch.as_tensor(part, device=x.device).expand(lead)])
        val = vals.expand_as(x)
    if sel is not None:
        m = m & sel.reshape(*lead, *([1] * len(fd.in_shape)))
    return torch.where(m, val, x)
