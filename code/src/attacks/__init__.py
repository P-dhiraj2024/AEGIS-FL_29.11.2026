"""Attack registry.

Data poisoning (applied inside local training, fl/client.Poison): label_flip, dba, neurotoxin.
Model poisoning (replace the malicious updates after local training, full knowledge of the
round's benign updates as in the cited papers): sign_flip, gaussian, lie, min_max, min_sum,
adaptive (defence-aware, attacks/adaptive.py).
"""
from __future__ import annotations

import torch

from core.attacks import poisoning as P

DATA_ATTACKS = ("label_flip", "dba", "neurotoxin")
MODEL_ATTACKS = ("sign_flip", "gaussian", "lie", "min_max", "min_sum", "adaptive")
BACKDOORS = ("dba", "neurotoxin")
ALL = ("none",) + DATA_ATTACKS + MODEL_ATTACKS


def model_poison(kind: str, own: torch.Tensor, benign: torch.Tensor, n_total: int, cfg: dict,
                 gen: torch.Generator) -> torch.Tensor:
    """own [m, d] honest updates of the malicious clients; benign [b, d]; returns [m, d]."""
    m = len(own)
    if kind == "sign_flip":
        return -cfg.get("sign_scale", 4.0) * own
    if kind == "gaussian":
        return torch.randn(own.shape, device=own.device, generator=gen) * cfg.get("gauss_sigma", 1.0)
    if kind == "lie":
        return P.lie(benign, m, n_total=n_total)
    if kind == "min_max":
        return P.min_max(benign, m)
    if kind == "min_sum":
        return P.min_sum(benign, m)
    raise ValueError(kind)
