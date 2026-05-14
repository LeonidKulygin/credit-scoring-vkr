from __future__ import annotations

import torch
import torch.nn as nn

from scoring.source_model import SourceScoringModel


class NextEventPredictionModel(nn.Module):
    def __init__(self, base_encoder: SourceScoringModel, d_model: int, n_num_features: int, cat_cardinalities: list[int]):
        super().__init__()
        self.base_encoder = base_encoder
        self.num_head = nn.Linear(base_encoder.score.in_features, n_num_features)
        self.cat_heads = nn.ModuleList([nn.Linear(base_encoder.score.in_features, c) for c in cat_cardinalities])
        self.num_loss = nn.MSELoss()
        self.cat_loss = nn.CrossEntropyLoss(ignore_index=0)

    def forward(self, batch: dict) -> tuple[torch.Tensor, list[torch.Tensor]]:
        emb = self.base_encoder.embed(batch)
        return self.num_head(emb), [head(emb) for head in self.cat_heads]

    def loss(self, batch: dict) -> torch.Tensor:
        lengths = batch["lengths"].clamp_min(1) - 1
        idx = torch.arange(batch["x_num"].shape[0], device=batch["x_num"].device)
        target_num = batch["x_num"][idx, lengths]
        target_cat = batch["x_cat"][idx, lengths]
        pred_num, pred_cat = self(batch)
        loss = self.num_loss(pred_num, target_num)
        for i, logits in enumerate(pred_cat):
            loss = loss + self.cat_loss(logits, target_cat[:, i])
        return loss
