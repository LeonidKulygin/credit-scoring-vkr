# Контракт данных

Каждый source-файл должен быть в формате parquet или csv и содержать:

- `client_id`
- `score_date`
- target-флаг `default_12m_90dpd`
- временную колонку события
- числовые признаки
- категориальные признаки

## Account

Ожидаемый временной ключ: `value_day`.

Ожидаемые признаки по умолчанию:

```text
amount
description_len
day_of_week
week_of_year
send_flag
operation_kind
currency
```

## Card

Ожидаемый временной ключ: `timestamp`.

Ожидаемые признаки по умолчанию:

```text
amount
hour
day_of_week
income_flag
ecom_flag
operation_type
mcc_group
country
city
payment_system
```

## BKI

Ожидаемый временной ключ: `open_date`.

Ожидаемые признаки по умолчанию:

```text
loan_amount
credit_limit
current_balance
payment_amount
current_bucket
max_dpd_24m
cnt_30p
cnt_60p
cnt_90p
clean_month_share
product_type
status
```
