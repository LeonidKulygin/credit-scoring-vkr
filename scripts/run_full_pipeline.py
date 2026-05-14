from __future__ import annotations

import subprocess
import sys


COMMANDS = [
    [sys.executable, "scripts/prepare_data.py"],
    [sys.executable, "scripts/train_source.py", "experiment=train_source_account_transformer", "train.fast_dev_run=true"],
    [sys.executable, "scripts/train_source.py", "experiment=train_source_card_bigru", "train.fast_dev_run=true"],
    [sys.executable, "scripts/train_source.py", "experiment=train_source_bki_lstm", "train.fast_dev_run=true"],
    [sys.executable, "scripts/extract_embeddings.py", "experiment=extract_embeddings"],
    [sys.executable, "scripts/train_aggregator.py", "experiment=train_logreg"],
    [sys.executable, "scripts/evaluate.py", "experiment=evaluate_oot", "model_type=logreg"],
]


def main() -> None:
    for cmd in COMMANDS:
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
