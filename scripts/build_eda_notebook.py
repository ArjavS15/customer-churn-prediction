"""Build the EDA notebook as a valid .ipynb file.

This script generates ``notebooks/customer_churn_eda.ipynb`` by assembling the
cells programmatically (avoids hand-editing JSON and quoting pitfalls).
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.12"},
    },
    "cells": [],
}


def md(source: str) -> None:
    nb["cells"].append(
        {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}
    )


def code(source: str) -> None:
    nb["cells"].append(
        {
            "cell_type": "code",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": source.splitlines(keepends=True),
        }
    )


md(
    "# Customer Churn — Exploratory Data Analysis\n"
    "\n"
    "IBM Telco Customer Churn dataset (7043 customers, 21 columns).\n"
    "\n"
    "This notebook executes end-to-end and reuses the `src.eda` module so that the "
    "analysis is reproducible and identical to the pipeline used elsewhere in the project."
)

md("## 1. Setup and data loading")

code(
    "import sys\n"
    "from pathlib import Path\n"
    "\n"
    "# Robustly locate the project root (parent of the 'src' directory), whether\n"
    "# this notebook is run from the project root or from the notebooks/ folder.\n"
    "_root = Path.cwd()\n"
    "for _candidate in (Path.cwd(), Path.cwd().parent, Path.cwd().parents[1]):\n"
    "    if (_candidate / 'src').exists():\n"
    "        _root = _candidate\n"
    "        break\n"
    "sys.path.insert(0, str(_root))\n"
    "\n"
    "import warnings\n"
    "warnings.filterwarnings('ignore')\n"
    "\n"
    "import pandas as pd\n"
    "import numpy as np\n"
    "import matplotlib.pyplot as plt\n"
    "import seaborn as sns\n"
    "\n"
    "from src import eda, config, data_loader, data_cleaning\n"
    "\n"
    "sns.set_theme(style='whitegrid')\n"
    "print('Libraries imported OK; project root =', _root)"
)

md("## 2. Load and inspect the raw dataset")

code(
    "raw = data_loader.load_raw_dataframe()\n"
    "data_loader.print_dataset_summary(raw)"
)

md("### Data quality: blanks, duplicates, inconsistent categories")

code(
    "blank = data_cleaning.identify_blank_strings(raw)\n"
    "print('Blank strings per column:')\n"
    "print(blank[blank > 0])\n"
    "print()\n"
    "print('Duplicate rows:', raw.duplicated().sum())\n"
    "print('Unique customerIDs:', raw['customerID'].nunique(), '/', len(raw))\n"
    "print('Inconsistent categories:', data_cleaning.identify_inconsistent_categories(raw))"
)

md("## 3. Clean the data (TotalCharges blanks -> 0.0, target -> 0/1)")

code(
    "df = eda.load_cleaned()\n"
    "print('TotalCharges dtype:', df['TotalCharges'].dtype)\n"
    "print('Churn dtype:', df['Churn'].dtype, '| values:', sorted(df['Churn'].unique()))\n"
    "print('Blanks converted to 0.0:', (df['TotalCharges'] == 0).sum(), 'rows')"
)

md("## 4. Run the full EDA and generate figures")

code(
    "stats = eda.run_all_eda(df)\n"
    "print('All EDA figures written to reports/figures/')"
)

md("## 5. Key statistics")

code(
    "print('Shape:', stats['shape'])\n"
    "print('Overall churn rate: %.2f%%' % (stats['churn_rate'] * 100))\n"
    "print('Churn counts:', stats['churn_counts'])\n"
    "print()\n"
    "print('Churn by contract:')\n"
    "print(stats['churn_by_contract'].to_string(index=False))\n"
    "print()\n"
    "print('Churn by payment method:')\n"
    "print(stats['churn_by_payment'].to_string(index=False))\n"
    "print()\n"
    "print('Churn by internet service:')\n"
    "print(stats['churn_by_internet'].to_string(index=False))\n"
    "print()\n"
    "print('Churn by senior citizen:')\n"
    "print(stats['churn_by_senior'].to_string(index=False))\n"
    "print()\n"
    "print('Churn by gender:')\n"
    "print(stats['churn_by_gender'].to_string(index=False))\n"
    "print()\n"
    "print('Churn by tech support:')\n"
    "print(stats['churn_by_techsupport'].to_string(index=False))\n"
    "print()\n"
    "print('Outliers (IQR):')\n"
    "print(stats['outliers'].to_string(index=False))"
)

md(
    "## 6. Five+ key EDA insights\n"
    "\n"
    "1. **Month-to-month contracts dominate churn** — 42.7% churn vs 11.3% (one-year) and 2.8% (two-year).\n"
    "2. **Electronic-check payers churn most** — 45.3% vs ~15–19% for automatic payment methods.\n"
    "3. **Fiber-optic customers churn far more** — 41.9% vs 19.0% (DSL) and 7.4% (no internet).\n"
    "4. **Senior citizens churn at ~1.8x the rate** of non-seniors (41.7% vs 23.6%).\n"
    "5. **Lack of tech support strongly predicts churn** — 41.6% without vs 15.2% with.\n"
    "6. **Gender has no meaningful effect** — 26.9% (Female) vs 26.2% (Male).\n"
    "7. **No IQR outliers** in tenure / MonthlyCharges / TotalCharges — the dataset is clean."
)

md(
    "## 7. Class imbalance\n"
    "\n"
    "The dataset is imbalanced: ~26.5% churners vs 73.5% non-churners. Accuracy "
    "alone is therefore misleading — a trivial \"always predict no-churn\" model "
    "would reach ~73.5% accuracy. This is why we use PR-AUC, F1 and recall, and "
    "apply SMOTE + class weighting during training."
)

out = Path("notebooks/customer_churn_eda.ipynb")
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(f"Built {out} with {len(nb['cells'])} cells")
