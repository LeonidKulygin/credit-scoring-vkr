from __future__ import annotations

import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 2048, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:, : x.size(1)])


class RNNSequenceEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int, cell_type: str, dropout: float, bidirectional: bool):
        super().__init__()
        cls = {"rnn": nn.RNN, "gru": nn.GRU, "lstm": nn.LSTM}[cell_type]
        self.rnn = cls(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
            batch_first=True,
        )
        self.output_dim = hidden_dim * (2 if bidirectional else 1)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None, lengths: torch.Tensor | None = None) -> torch.Tensor:
        if lengths is None:
            out, _ = self.rnn(x)
            return out
        lengths_cpu = lengths.detach().cpu().clamp_min(1)
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths_cpu, batch_first=True, enforce_sorted=False)
        packed_out, _ = self.rnn(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True, total_length=x.shape[1])
        return out


class TransformerSequenceEncoder(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, num_layers: int, dropout: float, max_len: int):
        super().__init__()
        self.pos = PositionalEncoding(d_model, max_len=max_len, dropout=dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.output_dim = d_model

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None, lengths: torch.Tensor | None = None) -> torch.Tensor:
        x = self.pos(x)
        return self.encoder(x, src_key_padding_mask=key_padding_mask)


class HTTransformerSequenceEncoder(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, num_layers: int, dropout: float, max_len: int):
        super().__init__()
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls, std=0.02)
        self.inner = TransformerSequenceEncoder(d_model, num_heads, d_ff, num_layers, dropout, max_len + 1)
        self.output_dim = d_model

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None, lengths: torch.Tensor | None = None) -> torch.Tensor:
        b = x.shape[0]
        cls = self.cls.expand(b, -1, -1)
        x = torch.cat([cls, x], dim=1)
        if key_padding_mask is not None:
            cls_mask = torch.zeros(b, 1, dtype=torch.bool, device=key_padding_mask.device)
            key_padding_mask = torch.cat([cls_mask, key_padding_mask], dim=1)
        return self.inner(x, key_padding_mask=key_padding_mask)


def build_sequence_encoder(config: dict, input_dim: int) -> nn.Module:
    typ = config["type"].lower()
    if typ in {"rnn", "gru", "lstm", "bigru", "bilstm"}:
        bidirectional = typ.startswith("bi") or bool(config.get("bidirectional", False))
        cell = typ.replace("bi", "")
        return RNNSequenceEncoder(
            input_dim=input_dim,
            hidden_dim=int(config.get("hidden_dim", config.get("d_model", 128))),
            num_layers=int(config.get("num_layers", 2)),
            cell_type=cell,
            dropout=float(config.get("dropout", 0.1)),
            bidirectional=bidirectional,
        )
    if typ == "transformer":
        return TransformerSequenceEncoder(
            d_model=input_dim,
            num_heads=int(config.get("num_heads", 8)),
            d_ff=int(config.get("d_ff", input_dim * 4)),
            num_layers=int(config.get("num_layers", 3)),
            dropout=float(config.get("dropout", 0.1)),
            max_len=int(config.get("max_len", 1024)),
        )
    if typ in {"ht_transformer", "ht-transformer"}:
        return HTTransformerSequenceEncoder(
            d_model=input_dim,
            num_heads=int(config.get("num_heads", 8)),
            d_ff=int(config.get("d_ff", input_dim * 4)),
            num_layers=int(config.get("num_layers", 3)),
            dropout=float(config.get("dropout", 0.1)),
            max_len=int(config.get("max_len", 1024)),
        )
    raise ValueError(f"Unknown sequence encoder: {typ}")
