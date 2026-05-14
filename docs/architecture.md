# Архитектура проекта

Проект реализует иерархический скоринговый контур.

```text
account events -> event encoder -> RNN/Transformer/CoLES -> account embedding
card events    -> event encoder -> RNN/Transformer/CoLES -> card embedding
bki events     -> event encoder -> RNN/Transformer/CoLES -> bki embedding

account embedding + card embedding + bki embedding -> tabular aggregator -> PD score
```

Нижний уровень предназначен для извлечения поведенческих представлений из событийных последовательностей. Верхний уровень предназначен для моделирования взаимодействия между источниками.

## Source encoders

Поддерживаются следующие supervised sequence encoders:

- RNN
- GRU
- LSTM
- BiGRU
- BiLSTM
- Transformer Encoder
- HT-Transformer-style encoder with CLS token

## Self-supervised encoders

Основной режим — CoLES. В проекте оставлен интерфейс к `pytorch-lifestream` и внутренняя CoLES-like реализация на PyTorch для запуска без зависимости от конкретной версии PTLS API.

Альтернативный режим — Next Event Prediction / NTP. Он вынесен в `src/scoring/ntp.py`.

## Aggregators

Поддерживаются:

- Logistic Regression
- CatBoost
- FT-Transformer
- TabM + PiecewiseLinearEmbeddings

TabM реализован через официальный пакет `tabm`. PLE реализован через официальный пакет `rtdl_num_embeddings`.
