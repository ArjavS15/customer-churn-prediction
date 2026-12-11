# Raw data directory

This directory holds the **original, unmodified** dataset file.

## Source

- **Dataset:** IBM Telco Customer Churn
- **Preferred source:** https://www.kaggle.com/datasets/blastchar/telco-customer-churn
- **Public mirror (used by the automated downloader):**
  https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv

## Expected file

```
Telco-Customer-Churn.csv
```

## How to obtain the dataset

### Option 1 — Automated download (no credentials needed)

```bash
python -c "from src import data_loader; data_loader.download_dataset()"
```

### Option 2 — Kaggle API (requires credentials)

1. Place your `kaggle.json` API token in `~/.kaggle/kaggle.json`.
2. Run:

```bash
python -c "from src import data_loader; data_loader.download_dataset(prefer_kaggle=True)"
```

### Option 3 — Manual download

Download the CSV from the preferred Kaggle link above and save it here as
`Telco-Customer-Churn.csv`.

## Important disclosure

This is the **historical IBM Telco sample dataset**.  Patterns learned from it
do **not** guarantee performance on another company's customer base.  The file
must not be modified; cleaning is performed in a separate pipeline and written
to `data/processed/`.
