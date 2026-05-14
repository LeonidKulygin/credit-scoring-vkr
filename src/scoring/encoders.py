from __future__ import annotations

import torch
import torch.nn as nn


class NumericEncoder(nn.Module):
    def __init__(self, n_features: int, d_model: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(n_features),
            nn.Linear(n_features, d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CategoricalEncoder(nn.Module):
    def __init__(self, cardinalities: list[int], d_embedding: int):
        super().__init__()
        self.embeddings = nn.ModuleList([nn.Embedding(max(c, 1), d_embedding, padding_idx=0) for c in cardinalities])
        self.output_dim = len(cardinalities) * d_embedding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if len(self.embeddings) == 0:
            return x.new_zeros((*x.shape[:-1], 0), dtype=torch.float32)
        parts = [emb(x[..., i].clamp_min(0)) for i, emb in enumerate(self.embeddings)]
        return torch.cat(parts, dim=-1)


class EventEncoder(nn.Module):
    def __init__(self, n_num_features: int, cat_cardinalities: list[int], d_model: int, cat_embedding_dim: int = 16, dropout: float = 0.1):
        super().__init__()
        self.num = NumericEncoder(n_num_features, d_model, dropout)
        self.cat = CategoricalEncoder(cat_cardinalities, cat_embedding_dim)
        self.proj = nn.Sequential(
            nn.Linear(d_model + self.cat.output_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        z_num = self.num(x_num)
        z_cat = self.cat(x_cat)
        return self.proj(torch.cat([z_num, z_cat], dim=-1))
