from __future__ import annotations

import hydra
from omegaconf import DictConfig

from scoring.data import prepare_all_sources
from scoring.utils import seed_everything


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    seed_everything(int(cfg.seed))
    prepare_all_sources(cfg)


if __name__ == "__main__":
    main()
