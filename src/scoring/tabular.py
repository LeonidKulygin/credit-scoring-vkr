from __future__ import annotations

import torch
import torch.nn as nn


class MLPBaseline(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 512, n_blocks: int = 3, dropout: float = 0.1):
        super().__init__()
        layers = []
        d = input_dim
        for _ in range(n_blocks):
            layers.extend([nn.Linear(d, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.SiLU(), nn.Dropout(dropout)])
            d = hidden_dim
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class TabMWithPLE(nn.Module):
    def __init__(self, input_dim: int, bins, config: dict):
        super().__init__()
        from rtdl_num_embeddings import PiecewiseLinearEmbeddings
        from tabm import TabM
        ple_cfg = config["ple"]
        tabm_cfg = config["tabm"]
        self.model = TabM.make(
            n_num_features=input_dim,
            num_embeddings=PiecewiseLinearEmbeddings(
                bins,
                d_embedding=int(ple_cfg.get("d_embedding", 12)),
                activation=bool(ple_cfg.get("activation", False)),
                version=str(ple_cfg.get("version", "B")),
            ),
            d_out=1,
            arch_type=str(tabm_cfg.get("arch_type", "tabm")),
            k=int(tabm_cfg.get("k", 32)),
            n_blocks=int(tabm_cfg.get("n_blocks", 3)),
            d_block=int(tabm_cfg.get("d_block", 512)),
            dropout=float(tabm_cfg.get("dropout", 0.1)),
        )

    @property
    def k(self) -> int:
        return int(self.model.k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x).squeeze(-1)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.forward(x)
        return torch.sigmoid(logits).mean(dim=1)


class FTTransformerAggregator(nn.Module):
    def __init__(self, input_dim: int, d_token: int, num_layers: int, num_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(input_dim, d_token) * 0.02)
        self.bias = nn.Parameter(torch.zeros(input_dim, d_token))
        self.cls = nn.Parameter(torch.zeros(1, 1, d_token))
        layer = nn.TransformerEncoderLayer(
            d_model=d_token,
            nhead=num_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.head = nn.Sequential(nn.LayerNorm(d_token), nn.Linear(d_token, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)
        cls = self.cls.expand(x.shape[0], -1, -1)
        h = self.encoder(torch.cat([cls, tokens], dim=1))
        return self.head(h[:, 0]).squeeze(-1)


def build_tabular_torch_model(config: dict, bins=None) -> nn.Module:
    typ = config["type"]
    if typ == "tabm_ple":
        return TabMWithPLE(int(config["input_dim"]), bins=bins, config=config)
    if typ == "ft_transformer":
        return FTTransformerAggregator(
            input_dim=int(config["input_dim"]),
            d_token=int(config.get("d_token", 64)),
            num_layers=int(config.get("num_layers", 3)),
            num_heads=int(config.get("num_heads", 8)),
            d_ff=int(config.get("d_ff", 256)),
            dropout=float(config.get("dropout", 0.1)),
        )
    if typ == "mlp":
        return MLPBaseline(input_dim=int(config["input_dim"]))
    raise ValueError(f"Unsupported torch tabular model: {typ}")
