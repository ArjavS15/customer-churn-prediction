"""Dataset acquisition and loading.

This module implements the documented acquisition workflow:

1. Check whether ``data/raw/Telco-Customer-Churn.csv`` already exists.
2. If present, load it directly.
3. If missing, try to download it from the public mirror URL.
4. Optionally support the Kaggle API when credentials are configured.
5. Validate the file (shape, required columns, target values).
6. Raise meaningful, actionable errors when the dataset is unavailable.

The raw file is never modified.  Cleaning happens in a separate module
(``data_cleaning.py``) and writes to ``data/processed/``.

Important disclosure: this is the historical IBM Telco sample dataset.  The
patterns learned from it do not generalise to another company's customer base.
"""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional

import pandas as pd

from . import config


class DataUnavailableError(RuntimeError):
    """Raised when the dataset cannot be found or downloaded."""


class DataValidationError(ValueError):
    """Raised when a loaded dataset fails schema validation."""


# --------------------------------------------------------------------------- #
# Low-level helpers
# --------------------------------------------------------------------------- #
def _download_bytes(
    url: str, timeout: int = 60, headers: Optional[dict] = None
) -> bytes:
    """Download ``url`` and return the raw bytes, raising on failure.

    Tries, in order: ``urllib`` (with retries) → ``requests`` (if installed) →
    ``curl.exe`` (bundled with Windows 10+) → PowerShell ``Invoke-WebRequest``.
    Different environments block different clients (e.g. some networks reset
    urllib TLS connections while curl succeeds), so a fallback chain keeps the
    acquisition workflow reliable without extra dependencies.
    """
    base_headers = {"User-Agent": "churn-ml-pipeline/1.0"}
    if headers:
        base_headers.update(headers)
    errors: list[str] = []

    # 1) urllib with retries.
    for attempt in range(3):
        try:
            request = urllib.request.Request(url, headers=base_headers)
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except Exception as exc:  # noqa: BLE001 - record and try next method
            errors.append(f"urllib: {exc}")
            if attempt < 2:
                time.sleep(1.0 * (attempt + 1))

    # 2) requests, when available.
    try:
        import requests

        response = requests.get(url, timeout=timeout, headers=base_headers)
        response.raise_for_status()
        return response.content
    except Exception as exc:  # noqa: BLE001
        errors.append(f"requests: {exc}")

    # 3) curl.exe (ships with Windows 10+ and most Unix systems).
    curl = shutil.which("curl")
    if curl:
        try:
            cmd = [curl, "-fsSL", "--max-time", str(timeout)]
            for key, value in base_headers.items():
                cmd += ["-H", f"{key}: {value}"]
            cmd.append(url)
            result = subprocess.run(cmd, capture_output=True, check=True)
            if result.stdout:
                return result.stdout
        except Exception as exc:  # noqa: BLE001
            errors.append(f"curl: {exc}")

    # 4) PowerShell Invoke-WebRequest as a last resort on Windows.
    if os.name == "nt" and shutil.which("powershell"):
        try:
            header_ps = "; ".join(
                f"$h['{k}'] = '{v}'" for k, v in base_headers.items()
            )
            script = (
                "[Net.ServicePointManager]::SecurityProtocol = "
                "[Net.SecurityProtocolType]::Tls12; "
                f"$h = @{{}}; {header_ps}; "
                f"(Invoke-WebRequest -Uri '{url}' -Headers $h -UseBasicParsing).RawContentStream.ToArray()"
            )
            result = subprocess.run(
                ["powershell", "-NoProfile", "-Command", script],
                capture_output=True,
                timeout=timeout,
                check=True,
            )
            if result.stdout:
                return result.stdout
        except Exception as exc:  # noqa: BLE001
            errors.append(f"powershell: {exc}")

    raise DataUnavailableError(
        f"Failed to download dataset from {url}. Attempts: " + " | ".join(errors)
    )


def _extract_csv_from_zip(archive_bytes: bytes) -> bytes:
    """Return the first CSV file found inside a ZIP archive as bytes."""
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        csv_names = [n for n in archive.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            raise DataValidationError("Downloaded ZIP archive contains no CSV file.")
        return archive.read(csv_names[0])


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def dataset_exists(path: Optional[Path] = None) -> bool:
    """Return True when the raw CSV already exists on disk."""
    path = path or config.RAW_CSV_PATH
    return path.exists()


def download_dataset(
    destination: Optional[Path] = None,
    prefer_kaggle: bool = False,
    kaggle_slug: Optional[str] = None,
) -> Path:
    """Download the raw dataset into ``data/raw/``.

    Parameters
    ----------
    destination:
        Target path for the downloaded CSV.  Defaults to
        ``config.RAW_CSV_PATH``.
    prefer_kaggle:
        When True, attempt the Kaggle API first (requires ``~/.kaggle/kaggle.json``
        credentials).  Falls back to the public mirror when it fails.
    kaggle_slug:
        Kaggle dataset identifier, e.g. ``"blastchar/telco-customer-churn"``.

    Returns
    -------
    Path
        The path to the downloaded CSV.

    Raises
    ------
    DataUnavailableError
        When no download source succeeds.
    """
    destination = destination or config.RAW_CSV_PATH
    destination.parent.mkdir(parents=True, exist_ok=True)

    # 1) Optional Kaggle API path.
    if prefer_kaggle:
        slug = kaggle_slug or config.DATASET_KAGGLE_SLUG
        try:
            _download_via_kaggle(slug, destination)
            if destination.exists():
                return destination
        except Exception as exc:  # noqa: BLE001 - fall through to mirror
            print(f"[data_loader] Kaggle download failed ({exc}); trying mirror...")

    # 2) Multi-source fallback: GitHub Contents API first (works even when
    #    raw.githubusercontent.com is blocked), then the plain raw mirror.
    sources: list[tuple[str, dict]] = [
        (config.DATASET_GITHUB_API_URL, {"Accept": "application/vnd.github.raw"}),
        (config.DATASET_ALTERNATE_URL, {}),
    ]
    last_error: Optional[Exception] = None
    for url, extra_headers in sources:
        print(f"[data_loader] Downloading dataset from {url}")
        try:
            archive_bytes = _download_bytes(url, headers=extra_headers)
            data_bytes = (
                _extract_csv_from_zip(archive_bytes)
                if _looks_like_zip(archive_bytes)
                else archive_bytes
            )
            destination.write_bytes(data_bytes)
            return destination
        except Exception as exc:  # noqa: BLE001 - try the next source
            last_error = exc
            print(f"[data_loader] Source failed ({exc}); trying next...")

    raise DataUnavailableError(
        f"All download sources failed. Last error: {last_error}. "
        f"Preferred source: {config.DATASET_SOURCE_URL}"
    )


def _looks_like_zip(data: bytes) -> bool:
    """Heuristic: ZIP archives begin with the ``PK`` magic bytes."""
    return data[:2] == b"PK"


def _download_via_kaggle(slug: str, destination: Path) -> None:
    """Download a dataset using the Kaggle API (requires credentials)."""
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as exc:
        raise DataUnavailableError(
            "The 'kaggle' package is not installed. "
            "Install it with: pip install kaggle"
        ) from exc

    api = KaggleApi()
    api.authenticate()
    api.dataset_download_files(slug, path=str(destination.parent), unzip=True)


def load_raw_dataframe(path: Optional[Path] = None) -> pd.DataFrame:
    """Load and validate the raw dataset.

    Parameters
    ----------
    path:
        Path to the raw CSV.  Defaults to ``config.RAW_CSV_PATH``.

    Returns
    -------
    pandas.DataFrame
        The validated raw dataframe.  No transformations are applied beyond
        what ``pd.read_csv`` does during parsing.

    Raises
    ------
    DataUnavailableError
        When the file is missing.
    DataValidationError
        When required columns are missing or the target is invalid.
    """
    path = path or config.RAW_CSV_PATH
    if not path.exists():
        raise DataUnavailableError(
            f"Dataset not found at {path}. "
            f"Run `download_dataset()` or place the CSV there manually. "
            f"Preferred source: {config.DATASET_SOURCE_URL}"
        )

    dataframe = pd.read_csv(path)
    validate_dataframe(dataframe, path)
    return dataframe


def validate_dataframe(dataframe: pd.DataFrame, source: object = "dataset") -> None:
    """Validate that a dataframe conforms to the expected Telco schema."""
    missing = [col for col in config.EXPECTED_COLUMNS if col not in dataframe.columns]
    if missing:
        raise DataValidationError(
            f"{source}: missing required columns: {missing}"
        )

    if dataframe.empty:
        raise DataValidationError(f"{source}: dataset is empty.")

    # The target must contain only the two expected labels.
    unexpected = set(dataframe[config.TARGET_COLUMN].unique()) - {"Yes", "No"}
    if unexpected:
        raise DataValidationError(
            f"{source}: unexpected target values {unexpected}; expected 'Yes'/'No'."
        )


def print_dataset_summary(dataframe: pd.DataFrame) -> None:
    """Print shape, dtypes, missing values and target distribution.

    This is the human-readable report required by the acquisition workflow.
    """
    print("=" * 70)
    print("DATASET SUMMARY")
    print("=" * 70)
    print(f"Shape            : {dataframe.shape[0]} rows x {dataframe.shape[1]} columns")
    print("\nColumn names:")
    for i, col in enumerate(dataframe.columns, 1):
        print(f"  {i:>2}. {col}")

    print("\nData types:")
    for col, dtype in dataframe.dtypes.items():
        print(f"  {col:<20} {dtype}")

    print("\nMissing values (per column):")
    missing = dataframe.isnull().sum()
    if missing.sum() == 0:
        print("  None")
    else:
        for col, count in missing[missing > 0].items():
            print(f"  {col:<20} {count}")

    print("\nTarget distribution (Churn):")
    for value, count in dataframe[config.TARGET_COLUMN].value_counts().items():
        share = count / len(dataframe) * 100
        print(f"  {value:<6} {count:>5}  ({share:.1f}%)")

    print("=" * 70)
