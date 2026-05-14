# credit-scoring-vkr

Репозиторий содержит исследовательскую реализацию скорингового пайплайна для ВКР «Разработка нейросетевой модели с кросс-модульным взаимодействием для кредитного скоринга физических лиц».

Проект построен вокруг трех событийных источников клиента:

1. `account` — транзакции расчетного счета.
2. `card` — карточные транзакции.
3. `bki` — данные бюро кредитных историй.

Архитектурная схема соответствует экспериментальной логике ВКР:

```text
raw events
  -> source-specific preprocessing
  -> source sequence encoders: RNN / GRU / LSTM / BiGRU / BiLSTM / Transformer / HT-Transformer-style
  -> supervised source embeddings or CoLES embeddings
  -> joined client embedding table
  -> aggregators: Logistic Regression / CatBoost / FT-Transformer / TabM + PLE
  -> validation and OOT evaluation by GINI, ROC-AUC, PR-AUC, KS, Brier Score
```

## Стек

- Python 3.10+
- PyTorch
- PyTorch Lightning
- Hydra
- pytorch-lifestream
- tabm
- rtdl_num_embeddings
- CatBoost
- scikit-learn
- pandas
- pyarrow
- numpy

## Установка

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

Для CPU-окружения достаточно стандартного `torch`. Для GPU-окружения установите версию PyTorch под вашу CUDA до установки зависимостей проекта.

## Структура

```text
credit-scoring-vkr/
├── configs/
│   ├── config.yaml
│   ├── data/default.yaml
│   ├── model/*.yaml
│   ├── train/default.yaml
│   └── experiment/*.yaml
├── src/scoring/
│   ├── data.py
│   ├── datasets.py
│   ├── encoders.py
│   ├── sequence_models.py
│   ├── pooling.py
│   ├── source_model.py
│   ├── ptls_coles.py
│   ├── ple.py
│   ├── tabular.py
│   ├── lightning_modules.py
│   ├── catboost_runner.py
│   ├── metrics.py
│   ├── evaluation.py
│   └── utils.py
├── scripts/
│   ├── prepare_data.py
│   ├── train_source.py
│   ├── train_coles.py
│   ├── extract_embeddings.py
│   ├── train_aggregator.py
│   ├── evaluate.py
│   └── predict.py
└── artifacts/
```

## Быстрый запуск на synthetic data

Проект содержит генератор синтетических событийных данных. Он нужен для проверки пайплайна без доступа к банковским данным.

```bash
python scripts/prepare_data.py
```

После этого будут созданы:

```text
data/processed/account/events.parquet
data/processed/card/events.parquet
data/processed/bki/events.parquet
data/splits/split.parquet
```

## Обучение supervised source encoder

```bash
python scripts/train_source.py experiment=train_source_account_transformer
python scripts/train_source.py experiment=train_source_card_bigru
python scripts/train_source.py experiment=train_source_bki_lstm
```

Каждый source encoder сохраняет checkpoint и может использоваться как feature extractor.

## Обучение CoLES

```bash
python scripts/train_coles.py experiment=train_coles_account
python scripts/train_coles.py experiment=train_coles_card
python scripts/train_coles.py experiment=train_coles_bki
```

Файл `src/scoring/ptls_coles.py` содержит два уровня реализации:

1. `PTLSAvailableChecker` и `PTLSFactory` — интерфейс к установленной библиотеке `pytorch-lifestream`.
2. `ContrastiveSequenceEncoder` — внутренняя CoLES-like реализация на PyTorch для воспроизводимого запуска без жесткой зависимости от конкретной версии PTLS API.

В промышленной версии проекта рекомендуется заменить fallback-модуль на прямую конфигурацию PTLS `CoLESModule`, `PaddedBatch`, `TrxEncoder` и соответствующий sequence encoder.

## Извлечение эмбеддингов

```bash
python scripts/extract_embeddings.py experiment=extract_embeddings
```

Результат:

```text
data/embeddings/account.parquet
data/embeddings/card.parquet
data/embeddings/bki.parquet
data/embeddings/joined.parquet
```

В joined-файле ожидается табличное представление клиента:

```text
client_id
score_date
target
account_emb_0 ... account_emb_127
card_emb_0 ... card_emb_63
bki_emb_0 ... bki_emb_255
split
```

## Обучение агрегаторов

### TabM + PLE

```bash
python scripts/train_aggregator.py experiment=train_tabm_ple
```

Агрегатор использует:

- `tabm.TabM.make`
- `rtdl_num_embeddings.compute_bins`
- `rtdl_num_embeddings.PiecewiseLinearEmbeddings`
- BCEWithLogitsLoss по каждому ensemble-head независимо
- усреднение вероятностей на inference

### CatBoost

```bash
python scripts/train_aggregator.py experiment=train_catboost
```

CatBoost сохраняется в `artifacts/models/catboost.cbm`.

### Logistic Regression

```bash
python scripts/train_aggregator.py experiment=train_logreg
```

### FT-Transformer

```bash
python scripts/train_aggregator.py experiment=train_ft_transformer
```

## Оценка

```bash
python scripts/evaluate.py experiment=evaluate_oot
```

Метрики сохраняются в:

```text
artifacts/metrics/evaluation.json
artifacts/predictions/oot_predictions.parquet
```

Считаются:

- ROC-AUC
- GINI
- PR-AUC
- KS
- Brier Score
- LogLoss
- bad rate by score quantile
- approval curve

## Конфигурация реальных данных

Основной файл схемы находится в `configs/data/default.yaml`.

Для адаптации под реальные parquet-таблицы необходимо изменить:

```yaml
columns:
  client_id: client_id
  score_date: score_date
  target: default_12m_90dpd

sources:
  account:
    raw_path: data/raw/account.parquet
    time_col: value_day
    max_seq_len: 550
    numeric_cols: [...]
    categorical_cols: [...]

  card:
    raw_path: data/raw/card.parquet
    time_col: timestamp
    max_seq_len: 750
    numeric_cols: [...]
    categorical_cols: [...]

  bki:
    raw_path: data/raw/bki.parquet
    time_col: open_date
    max_seq_len: 50
    numeric_cols: [...]
    categorical_cols: [...]
```

## Методологические ограничения

Репозиторий не содержит банковских данных и не содержит персональных данных. Синтетический генератор предназначен только для проверки целостности пайплайна. Для получения научно значимых результатов необходимо заменить synthetic data на реальные обезличенные источники и зафиксировать временное разбиение train / validation / OOT.

## Основные команды

```bash
make prepare
make source-account
make coles-account
make embeddings
make tabm
make catboost
make evaluate
```

## Проверка качества кода

```bash
python -m compileall src scripts
pytest
```
