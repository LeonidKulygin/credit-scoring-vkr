from __future__ import annotations

import importlib.util
import random

import torch
import torch.nn as nn

from scoring.source_model import SourceScoringModel


class PTLSAvailableChecker:
    @staticmethod
    def available() -> bool:
        return importlib.util.find_spec("ptls") is not None


class PTLSFactory:
    def __init__(self):
        if not PTLSAvailableChecker.available():
            raise ImportError("pytorch-lifestream is not installed or ptls package is unavailable")

    def status(self) -> dict[str, bool]:
        return {"ptls_available": True}


class ContrastiveSequenceEncoder(nn.Module):
    def __init__(self, base_encoder: SourceScoringModel, projection_dim: int, min_crop_len: int, max_crop_ratio: float):
        super().__init__()
        self.base_encoder = base_encoder
        emb_dim = base_encoder.score.in_features
        self.projection = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.SiLU(), nn.Linear(emb_dim, projection_dim))
        self.min_crop_len = min_crop_len
        self.max_crop_ratio = max_crop_ratio

    def _crop(self, batch: dict) -> dict:
        x_num = batch["x_num"]
        x_cat = batch["x_cat"]
        mask = batch["key_padding_mask"]
        lengths = batch["lengths"]
        b, t = x_num.shape[:2]
        new_num = torch.zeros_like(x_num)
        new_cat = torch.zeros_like(x_cat)
        new_mask = torch.ones_like(mask)
        new_lengths = torch.zeros_like(lengths)
        for i in range(b):
            length = int(lengths[i].item())
            if length <= self.min_crop_len:
                start = 0
                crop_len = length
            else:
                upper = max(self.min_crop_len + 1, int(length * self.max_crop_ratio))
                crop_len = random.randint(self.min_crop_len, min(length, upper))
                start = random.randint(0, length - crop_len)
            new_num[i, :crop_len] = x_num[i, start : start + crop_len]
            new_cat[i, :crop_len] = x_cat[i, start : start + crop_len]
            new_mask[i, :crop_len] = False
            new_lengths[i] = crop_len
        out = dict(batch)
        out["x_num"] = new_num
        out["x_cat"] = new_cat
        out["key_padding_mask"] = new_mask
        out["lengths"] = new_lengths
        return out

    def encode(self, batch: dict) -> torch.Tensor:
        return self.projection(self.base_encoder.embed(batch))

    def contrastive_pair(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encode(self._crop(batch)), self.encode(self._crop(batch))

    def forward(self, batch: dict) -> torch.Tensor:
        return self.encode(batch)
