from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from omegaconf import DictConfig

from scoring.utils import ensure_dir, read_frame, write_frame


@dataclass(frozen=True)
class SourceSchema:
    name: str
    raw_path: Path
    processed_path: Path
    time_col: str
    max_seq_len: int
    embedding_dim: int
    numeric_cols: list[str]
    categorical_cols: list[str]


def parse_source_schema(cfg: DictConfig, source: str) -> SourceSchema:
    src = cfg.data.sources[source]
    return SourceSchema(
        name=source,
        raw_path=Path(src.raw_path),
        processed_path=Path(src.processed_path),
        time_col=str(src.time_col),
        max_seq_len=int(src.max_seq_len),
        embedding_dim=int(src.embedding_dim),
        numeric_cols=list(src.numeric_cols),
        categorical_cols=list(src.categorical_cols),
    )


def generate_synthetic_source(cfg: DictConfig, source: str) -> pd.DataFrame:
    schema = parse_source_schema(cfg, source)
    rng = np.random.default_rng(int(cfg.seed) + hash(source) % 10_000)
    n_clients = int(cfg.data.synthetic_n_clients)
    default_rate = float(cfg.data.synthetic_default_rate)
    client_ids = np.arange(n_clients)
    score_dates = pd.date_range("2024-01-01", periods=n_clients, freq="D").to_series().sample(n_clients, replace=True, random_state=int(cfg.seed)).sort_values().to_numpy()
    target = rng.binomial(1, default_rate, n_clients)
    rows = []
    for client_id, score_date, y in zip(client_ids, score_dates, target):
        if source == "bki":
            length = int(rng.integers(1, 18))
        elif source == "card":
            length = int(rng.integers(8, 80))
        else:
            length = int(rng.integers(6, 70))
        for t in range(length):
            row: dict[str, Any] = {
                cfg.data.columns.client_id: int(client_id),
                cfg.data.columns.score_date: pd.Timestamp(score_date),
                cfg.data.columns.target: int(y),
            }
            row[schema.time_col] = pd.Timestamp(score_date) - pd.Timedelta(days=int(rng.integers(1, 365)))
            for col in schema.numeric_cols:
                base = rng.normal(0, 1)
                row[col] = float(base + 0.35 * y + 0.03 * t)
            for col in schema.categorical_cols:
                row[col] = f"{col}_{int(rng.integers(0, 12))}"
            if source == "account" and "amount" in schema.numeric_cols:
                row["amount"] = float(rng.normal(-500 * y, 5000))
            if source == "card" and "amount" in schema.numeric_cols:
                row["amount"] = float(rng.normal(-200 * y, 2500))
            if source == "bki" and "max_dpd_24m" in schema.numeric_cols:
                row["max_dpd_24m"] = float(max(0, rng.normal(15 + 45 * y, 20)))
            rows.append(row)
    return pd.DataFrame(rows)


def load_or_generate_source(cfg: DictConfig, source: str) -> pd.DataFrame:
    schema = parse_source_schema(cfg, source)
    if schema.raw_path.exists():
        return read_frame(schema.raw_path)
    if bool(cfg.data.synthetic_if_missing):
        return generate_synthetic_source(cfg, source)
    raise FileNotFoundError(schema.raw_path)


def factorize_categories(df: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, dict[str, dict[str, int]]]:
    mappings: dict[str, dict[str, int]] = {}
    out = df.copy()
    for col in cols:
        values = out[col].fillna("__MISSING__").astype(str)
        uniques = sorted(values.unique().tolist())
        mapping = {v: i + 1 for i, v in enumerate(uniques)}
        mapping["__MISSING__"] = 0
        out[col] = values.map(mapping).fillna(0).astype("int64")
        mappings[col] = mapping
    return out, mappings


def normalize_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        x = pd.to_numeric(out[col], errors="coerce")
        med = x.median()
        q25 = x.quantile(0.25)
        q75 = x.quantile(0.75)
        scale = float(q75 - q25)
        if not np.isfinite(scale) or scale == 0.0:
            scale = float(x.std()) if float(x.std()) > 0 else 1.0
        out[col] = ((x.fillna(med) - med) / scale).astype("float32")
    return out


def assign_temporal_split(df: pd.DataFrame, cfg: DictConfig) -> pd.DataFrame:
    out = df.copy()
    score_col = cfg.data.columns.score_date
    split_col = cfg.data.columns.split
    score_date = pd.to_datetime(out[score_col])
    train_until = pd.Timestamp(cfg.data.splits.train_until)
    valid_until = pd.Timestamp(cfg.data.splits.valid_until)
    oot_from = pd.Timestamp(cfg.data.splits.oot_from)
    out[split_col] = "train"
    out.loc[(score_date > train_until) & (score_date <= valid_until), split_col] = "valid"
    out.loc[score_date >= oot_from, split_col] = "oot"
    return out


def truncate_sequences(df: pd.DataFrame, cfg: DictConfig, schema: SourceSchema) -> pd.DataFrame:
    client_col = cfg.data.columns.client_id
    out = df.sort_values([client_col, schema.time_col]).copy()
    out["_rank"] = out.groupby(client_col).cumcount(ascending=False)
    out = out[out["_rank"] < schema.max_seq_len].drop(columns=["_rank"])
    return out.sort_values([client_col, schema.time_col]).reset_index(drop=True)


def prepare_source(cfg: DictConfig, source: str) -> pd.DataFrame:
    schema = parse_source_schema(cfg, source)
    df = load_or_generate_source(cfg, source)
    df = assign_temporal_split(df, cfg)
    df = normalize_numeric(df, schema.numeric_cols)
    df, _ = factorize_categories(df, schema.categorical_cols)
    df = truncate_sequences(df, cfg, schema)
    write_frame(df, schema.processed_path)
    return df


def prepare_all_sources(cfg: DictConfig) -> None:
    frames = []
    for source in cfg.data.sources.keys():
        df = prepare_source(cfg, source)
        cols = [cfg.data.columns.client_id, cfg.data.columns.score_date, cfg.data.columns.target, cfg.data.columns.split]
        frames.append(df[cols].drop_duplicates(cfg.data.columns.client_id))
    split = pd.concat(frames).drop_duplicates(cfg.data.columns.client_id)
    ensure_dir(Path(cfg.data.splits_dir))
    write_frame(split, Path(cfg.data.splits_dir) / "split.parquet")
