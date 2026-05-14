from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import torch


def compute_tree_or_quantile_bins(x_train: np.ndarray, y_train: np.ndarray | None, n_bins: int, tree_bins: bool, min_samples_leaf: int, min_impurity_decrease: float):
    from rtdl_num_embeddings import compute_bins
    x = torch.as_tensor(x_train, dtype=torch.float32)
    if tree_bins and y_train is not None:
        y = torch.as_tensor(y_train, dtype=torch.float32)
        return compute_bins(
            x,
            n_bins=n_bins,
            tree_kwargs={"min_samples_leaf": min_samples_leaf, "min_impurity_decrease": min_impurity_decrease},
            y=y,
            regression=False,
        )
    return compute_bins(x, n_bins=n_bins)


def save_bins(bins, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump([b.detach().cpu() if hasattr(b, "detach") else b for b in bins], path)


def load_bins(path: str | Path):
    bins = joblib.load(path)
    return [torch.as_tensor(b, dtype=torch.float32) for b in bins]
