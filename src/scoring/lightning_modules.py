from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import lightning.pytorch as pl
from torch.optim import AdamW

from scoring.metrics import binary_metrics, gini_score


class SourceLitModule(pl.LightningModule):
    def __init__(self, model: nn.Module, lr: float, weight_decay: float, pos_weight: float | None = None):
        super().__init__()
        self.model = model
        self.lr = lr
        self.weight_decay = weight_decay
        self.loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight) if pos_weight is not None else None)
        self.validation_outputs = []

    def forward(self, batch: dict) -> torch.Tensor:
        return self.model(batch)

    def training_step(self, batch: dict, batch_idx: int):
        logits = self(batch)
        loss = self.loss_fn(logits, batch["y"])
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        return loss

    def validation_step(self, batch: dict, batch_idx: int):
        logits = self(batch)
        loss = self.loss_fn(logits, batch["y"])
        score = torch.sigmoid(logits)
        self.validation_outputs.append((batch["y"].detach().cpu(), score.detach().cpu()))
        self.log("val_loss", loss, prog_bar=True, on_epoch=True)
        return loss

    def on_validation_epoch_end(self):
        if not self.validation_outputs:
            return
        y = torch.cat([a for a, _ in self.validation_outputs]).numpy()
        s = torch.cat([b for _, b in self.validation_outputs]).numpy()
        self.validation_outputs.clear()
        self.log("val_gini", gini_score(y, s), prog_bar=True)

    def configure_optimizers(self):
        return AdamW(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)


class TabularLitModule(pl.LightningModule):
    def __init__(self, model: nn.Module, lr: float, weight_decay: float, is_tabm: bool = False):
        super().__init__()
        self.model = model
        self.lr = lr
        self.weight_decay = weight_decay
        self.is_tabm = is_tabm
        self.loss_fn = nn.BCEWithLogitsLoss()
        self.validation_outputs = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def _loss(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.is_tabm and logits.ndim == 2:
            yk = y[:, None].expand_as(logits)
            return self.loss_fn(logits, yk)
        return self.loss_fn(logits, y)

    def _score(self, logits: torch.Tensor) -> torch.Tensor:
        if self.is_tabm and logits.ndim == 2:
            return torch.sigmoid(logits).mean(dim=1)
        return torch.sigmoid(logits)

    def training_step(self, batch: dict, batch_idx: int):
        logits = self(batch["x"])
        loss = self._loss(logits, batch["y"])
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        return loss

    def validation_step(self, batch: dict, batch_idx: int):
        logits = self(batch["x"])
        loss = self._loss(logits, batch["y"])
        score = self._score(logits)
        self.validation_outputs.append((batch["y"].detach().cpu(), score.detach().cpu()))
        self.log("val_loss", loss, prog_bar=True, on_epoch=True)
        return loss

    def on_validation_epoch_end(self):
        if not self.validation_outputs:
            return
        y = torch.cat([a for a, _ in self.validation_outputs]).numpy()
        s = torch.cat([b for _, b in self.validation_outputs]).numpy()
        self.validation_outputs.clear()
        metrics = binary_metrics(y, s)
        for k, v in metrics.items():
            self.log(f"val_{k}", v, prog_bar=k == "gini")

    def configure_optimizers(self):
        return AdamW(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)


class ContrastiveLitModule(pl.LightningModule):
    def __init__(self, model: nn.Module, lr: float, weight_decay: float, temperature: float):
        super().__init__()
        self.model = model
        self.lr = lr
        self.weight_decay = weight_decay
        self.temperature = temperature

    def training_step(self, batch: dict, batch_idx: int):
        z1, z2 = self.model.contrastive_pair(batch)
        loss = self.info_nce(z1, z2)
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        return loss

    def info_nce(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        z1 = torch.nn.functional.normalize(z1, dim=1)
        z2 = torch.nn.functional.normalize(z2, dim=1)
        logits = z1 @ z2.T / self.temperature
        labels = torch.arange(logits.shape[0], device=logits.device)
        return 0.5 * (torch.nn.functional.cross_entropy(logits, labels) + torch.nn.functional.cross_entropy(logits.T, labels))

    def configure_optimizers(self):
        return AdamW(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
