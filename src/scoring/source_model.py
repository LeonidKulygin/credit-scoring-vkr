from __future__ import annotations

import torch
import torch.nn as nn

from scoring.encoders import EventEncoder
from scoring.pooling import GatedAttentionPooling, MeanMaxPooling
from scoring.sequence_models import build_sequence_encoder


class SourceScoringModel(nn.Module):
    def __init__(
        self,
        n_num_features: int,
        cat_cardinalities: list[int],
        sequence_config: dict,
        embedding_dim: int,
        head_hidden_dim: int,
        feature_dropout: float,
        d_attn: int,
    ):
        super().__init__()
        d_model = int(sequence_config.get("d_model", sequence_config.get("input_dim", 128)))
        self.event_encoder = EventEncoder(n_num_features, cat_cardinalities, d_model=d_model, dropout=feature_dropout)
        self.sequence_encoder = build_sequence_encoder(sequence_config, input_dim=d_model)
        seq_dim = self.sequence_encoder.output_dim
        self.gated_pooling = GatedAttentionPooling(seq_dim, d_attn=d_attn)
        self.mean_max_pooling = MeanMaxPooling()
        head_in = seq_dim * 3
        self.embedding = nn.Sequential(
            nn.Linear(head_in, head_hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(head_hidden_dim),
            nn.Dropout(feature_dropout),
            nn.Linear(head_hidden_dim, embedding_dim),
            nn.SiLU(),
        )
        self.score = nn.Linear(embedding_dim, 1)

    def encode_events(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        return self.event_encoder(x_num, x_cat)

    def forward_features(self, batch: dict) -> torch.Tensor:
        z = self.encode_events(batch["x_num"], batch["x_cat"])
        h = self.sequence_encoder(z, key_padding_mask=batch.get("key_padding_mask"), lengths=batch.get("lengths"))
        if h.shape[1] != batch["key_padding_mask"].shape[1]:
            pad = torch.zeros(h.shape[0], h.shape[1] - batch["key_padding_mask"].shape[1], dtype=torch.bool, device=h.device)
            key_padding_mask = torch.cat([pad, batch["key_padding_mask"]], dim=1)
        else:
            key_padding_mask = batch["key_padding_mask"]
        gated, _ = self.gated_pooling(h, key_padding_mask=key_padding_mask)
        mean_max = self.mean_max_pooling(h, key_padding_mask=key_padding_mask)
        return torch.cat([gated, mean_max], dim=-1)

    def embed(self, batch: dict) -> torch.Tensor:
        return self.embedding(self.forward_features(batch))

    def forward(self, batch: dict) -> torch.Tensor:
        emb = self.embed(batch)
        return self.score(emb).squeeze(-1)
