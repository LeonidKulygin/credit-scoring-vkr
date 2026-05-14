from __future__ import annotations

import torch
import torch.nn as nn


class MeanMaxPooling(nn.Module):
    def forward(self, h: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        if key_padding_mask is None:
            return torch.cat([h.mean(dim=1), h.max(dim=1).values], dim=-1)
        valid = (~key_padding_mask).unsqueeze(-1).to(h.dtype)
        denom = valid.sum(dim=1).clamp_min(1.0)
        mean = (h * valid).sum(dim=1) / denom
        masked = h.masked_fill(key_padding_mask.unsqueeze(-1), torch.finfo(h.dtype).min)
        mx = masked.max(dim=1).values
        mx = torch.where(torch.isfinite(mx), mx, torch.zeros_like(mx))
        return torch.cat([mean, mx], dim=-1)


class GatedAttentionPooling(nn.Module):
    def __init__(self, d_model: int, d_attn: int = 128):
        super().__init__()
        self.proj_tanh = nn.Linear(d_model, d_attn)
        self.proj_sig = nn.Linear(d_model, d_attn)
        self.out = nn.Linear(d_attn, 1)

    def forward(self, h: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        a = torch.tanh(self.proj_tanh(h)) * torch.sigmoid(self.proj_sig(h))
        logits = self.out(a).squeeze(-1)
        if key_padding_mask is not None:
            logits = logits.masked_fill(key_padding_mask, torch.finfo(logits.dtype).min)
        weights = torch.softmax(logits, dim=1)
        pooled = (h * weights.unsqueeze(-1)).sum(dim=1)
        return pooled, weights
