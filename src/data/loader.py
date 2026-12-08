"""Dataset download and loading utilities for the UCI Bike Sharing dataset."""

import io
import zipfile
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

from src.utils.config import RAW_HOUR_CSV, REQUIRED_RAW_COLUMNS, UCI_DOWNLOAD_URLS
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


def is_valid_raw_dataset(path: Path) -> bool:
    """Check whether an existing hour.csv file is non-empty and has required columns."""
    if not path.exists() or not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        sample = pd.read_csv(path, nrows=5)
        return all(col in sample.columns for col in REQUIRED_RAW_COLUMNS)
    except Exception:
        return False


def download_uci_bike_sharing(
    target_path: Path = RAW_HOUR_CSV,
    timeout: int = 60,
    force: bool = False,
) -> Path:
    """Download hour.csv from the official UCI repository if not already valid."""
    target_path = Path(target_path)
    if not force and is_valid_raw_dataset(target_path):
        logger.info("Valid dataset already exists at %s; skipping download.", target_path)
        return target_path

    target_path.parent.mkdir(parents=True, exist_ok=True)
    last_error: Optional[Exception] = None

    for url in UCI_DOWNLOAD_URLS:
        try:
            logger.info("Downloading UCI Bike Sharing dataset from %s ...", url)
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()

            with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
                hour_members = [m for m in zf.namelist() if m.endswith("hour.csv")]
                if not hour_members:
                    raise ValueError(f"hour.csv not found inside archive from {url}")
                with zf.open(hour_members[0]) as src_f, open(target_path, "wb") as dst_f:
                    dst_f.write(src_f.read())

            if not is_valid_raw_dataset(target_path):
                raise ValueError(f"Downloaded file at {target_path} failed validation.")

            logger.info("Successfully downloaded and verified %s", target_path)
            return target_path
        except Exception as exc:
            last_error = exc
            logger.warning("Download attempt failed from %s: %s", url, exc)

    raise RuntimeError(
        f"Could not download UCI Bike Sharing dataset to {target_path}. Last error: {last_error}"
    )


def load_raw_data(path: Path = RAW_HOUR_CSV, download_if_missing: bool = True) -> pd.DataFrame:
    """Load the raw UCI hour.csv dataset and verify schema integrity."""
    path = Path(path)
    if not is_valid_raw_dataset(path):
        if download_if_missing:
            download_uci_bike_sharing(path)
        else:
            raise FileNotFoundError(f"Valid raw dataset not found at {path}")

    df = pd.read_csv(path)
    missing_cols = [c for c in REQUIRED_RAW_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset at {path} is missing required columns: {missing_cols}")

    if df.empty:
        raise ValueError(f"Dataset at {path} is empty.")

    logger.info("Loaded raw dataset from %s with shape %s", path, df.shape)
    return df
