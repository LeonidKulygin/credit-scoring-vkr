from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class WeightedBCEWithLogitsLoss(nn.Module):
    def __init__(self, pos_weight: float | None = None):
        super().__init__()
        self.register_buffer("pos_weight", torch.tensor(pos_weight) if pos_weight is not None else None)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.binary_cross_entropy_with_logits(logits, target, pos_weight=self.pos_weight)


class PairwiseLogLoss(nn.Module):
    def __init__(self, alpha: float = 0.2, tau: float = 1.0, neg_k: int = 64):
        super().__init__()
        self.alpha = alpha
        self.tau = tau
        self.neg_k = neg_k
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = self.bce(logits, target)
        pos = logits[target > 0.5]
        neg = logits[target <= 0.5]
        if pos.numel() == 0 or neg.numel() == 0:
            return bce
        if neg.numel() > self.neg_k:
            idx = torch.randperm(neg.numel(), device=neg.device)[: self.neg_k]
            neg = neg[idx]
        diff = (pos[:, None] - neg[None, :]) / self.tau
        pairwise = F.softplus(-diff).mean()
        return bce + self.alpha * pairwise


class TabMBCEWithLogitsLoss(nn.Module):
    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if logits.ndim == 2:
            target = target[:, None].expand_as(logits)
        return F.binary_cross_entropy_with_logits(logits, target)
