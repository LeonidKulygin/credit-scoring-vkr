prepare:
	python scripts/prepare_data.py

source-account:
	python scripts/train_source.py experiment=train_source_account_transformer

source-card:
	python scripts/train_source.py experiment=train_source_card_bigru

source-bki:
	python scripts/train_source.py experiment=train_source_bki_lstm

coles-account:
	python scripts/train_coles.py experiment=train_coles_account

coles-card:
	python scripts/train_coles.py experiment=train_coles_card

coles-bki:
	python scripts/train_coles.py experiment=train_coles_bki

embeddings:
	python scripts/extract_embeddings.py experiment=extract_embeddings

tabm:
	python scripts/train_aggregator.py experiment=train_tabm_ple

catboost:
	python scripts/train_aggregator.py experiment=train_catboost

evaluate:
	python scripts/evaluate.py experiment=evaluate_oot

test:
	python -m compileall src scripts && pytest
