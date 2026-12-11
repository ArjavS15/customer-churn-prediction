"""Command-line entry point for model training.

Run from the project root:
    python -m src.train

or:
    python scripts/train.py

This runs the full pipeline: data prep -> split -> tune 4 models -> evaluate ->
select best -> threshold -> persist model + metadata.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import train


if __name__ == "__main__":
    summary = train.run_full_pipeline(cv=5, verbose=True)
    print("\n=== TRAINING COMPLETE ===")
    print(f"Best model      : {summary['best_model_name']}")
    print(f"Threshold       : {summary['threshold']:.4f}")
    print("Best-model metrics at operating threshold:")
    for key, value in summary["best_metrics"].items():
        print(f"  {key:<10} : {value}")
