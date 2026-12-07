# Demo data

`demo_transactions.csv.gz` lets the dashboard run without downloading the full dataset (used by the
hosted demo). It holds the oldest 85,117 transactions (training history) and the next 100,000
(replayed as the live feed) from the [ULB Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
(Machine Learning Group, Université Libre de Bruxelles; Open Database License), de-duplicated,
sorted by time, with V1–V28 rounded to 4 decimals.
