"""Model factory and a flat-parameter view used by the batched (vmap) client trainer."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call

from .cnn import CNN28, CNN32
from .mlp_ids import MLPIDS


def build_model(fd) -> nn.Module:
    if fd.kind == "tabular":
        return MLPIDS(fd.in_shape[0], fd.n_classes)
    if fd.in_shape[-1] == 28:
        return CNN28(fd.n_classes, fd.in_shape[0])
    return CNN32(fd.n_classes, fd.in_shape[0])


def count_macs(model: nn.Module, in_shape) -> int:
    """Multiply-accumulates of one forward pass (Linear and Conv2d layers)."""
    macs = []

    def hook(m, i, o):
        if isinstance(m, nn.Linear):
            macs.append(m.in_features * m.out_features)
        elif isinstance(m, nn.Conv2d):
            macs.append(o[0].numel() * m.in_channels * m.kernel_size[0] * m.kernel_size[1] // m.groups)

    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Linear, nn.Conv2d))]
    with torch.no_grad():
        model(torch.zeros(1, *in_shape, device=next(model.parameters()).device))
    for h in hs:
        h.remove()
    return int(sum(macs))


class FlatModel:
    """Parameters as one flat vector w in R^d; `layers` = (start, end) slices, one per layer
    (weight and bias of a module together), used by the layer-wise sketch (Eq. sketch)."""

    def __init__(self, model: nn.Module):
        self.model = model
        self.names = [n for n, _ in model.named_parameters()]
        self.shapes = [p.shape for _, p in model.named_parameters()]
        self.numels = [p.numel() for _, p in model.named_parameters()]
        self.d = sum(self.numels)
        groups: dict[str, list[int]] = {}
        off = 0
        for n, k in zip(self.names, self.numels):
            groups.setdefault(n.rsplit(".", 1)[0], []).append(off)
            groups[n.rsplit(".", 1)[0]].append(off + k)
            off += k
        self.layers = [(min(v), max(v)) for v in groups.values()]

    def flat(self) -> torch.Tensor:
        return torch.cat([p.detach().reshape(-1) for p in self.model.parameters()])

    def unflatten(self, w: torch.Tensor) -> dict:
        return {n: t.view(s) for n, t, s in zip(self.names, torch.split(w, self.numels, -1), self.shapes)}

    def logits(self, w: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return functional_call(self.model, self.unflatten(w), (x,))

    def loss(self, w: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(self.logits(w, x), y)

    @torch.no_grad()
    def predict(self, w: torch.Tensor, x: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
        return torch.cat([self.logits(w, x[i:i + chunk]).argmax(-1) for i in range(0, len(x), chunk)])
