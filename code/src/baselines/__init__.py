"""Baseline defences, all run at the cloud on the plaintext updates of the round (they need
individual updates, so they cannot be combined with secure aggregation).

Common interface: ``aggregate(U, ctx) -> (update [d], flagged [K] bool or None)``;
optional ``eligible(rng) -> [N] bool`` for defences that ban detected clients (FLDetector).
ctx keys: t, clients (np [K]), g0 (root update, FLTrust), f (expected number of malicious
clients in the round, given to Krum / trimmed mean as in their papers), gen (torch.Generator).
"""
from __future__ import annotations

from .fldetector import FLDetector
from .freqfed import FreqFed
from .krum import Krum
from .median import Median
from .trimmed_mean import TrimmedMean
from .fltrust import FLTrust
from .flame import Flame


class FedAvg:
    needs_root = False

    def aggregate(self, U, ctx):
        return U.mean(0), None


def build_baseline(name: str, cfg: dict, n_clients: int, fm):
    if name == "fedavg":
        return FedAvg()
    if name == "krum":
        return Krum()
    if name == "trimmed_mean":
        return TrimmedMean()
    if name == "median":
        return Median()
    if name == "fltrust":
        return FLTrust()
    if name == "flame":
        return Flame(cfg.get("flame_lambda", 0.001))
    if name == "fldetector":
        return FLDetector(n_clients, fm.d, window=cfg.get("fld_window", 10))
    if name == "freqfed":
        return FreqFed(fm)
    if name in ("mt_fedhealrl", "rosefed"):
        raise NotImplementedError(f"{name}: algorithm description/code not available in this repo")
    raise ValueError(name)
