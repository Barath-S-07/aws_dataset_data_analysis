"""Initial data loading and profiling utilities for the Amazon dataset."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

COMMON_PLACEHOLDERS = {"", "na", "n/a", "null", "none", "nan", "-", "--", "?", "|"}


def load_raw_data(filepath: str | Path) -> pd.DataFrame:
    """Load the raw Amazon CSV dataset with validation."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at '{path}'. Place 'amazon.csv' in data/raw/."
        )
    df = pd.read_csv(path)
    logger.info("Loaded raw dataset from %s with shape %s", path, df.shape)
    return df


def build_missing_value_table(df: pd.DataFrame) -> pd.DataFrame:
    """Build a detailed missing-value and placeholder diagnostic table."""
    total_rows = len(df)
    records: list[dict[str, Any]] = []

    handling_recommendations = {
        "product_id": "Retain; required identifier.",
        "product_name": "Trim whitespace; retain as-is.",
        "category": "Parse hierarchy; retain original column.",
        "discounted_price": "Clean currency/commas to float; never impute with 0.",
        "actual_price": "Clean currency/commas to float; never impute with 0.",
        "discount_percentage": "Strip '%' to float; validate 0-100 range.",
        "rating": "Coerce malformed entries (e.g. '|') to NaN; exclude from rating stats.",
        "rating_count": "Strip commas to nullable Int64; retain NaN and add indicator.",
        "about_product": "Trim whitespace; retain optional text.",
        "user_id": "Retain as-is.",
        "user_name": "Trim whitespace; retain as-is.",
        "review_id": "Retain; use with product_id for deduplication.",
        "review_title": "Trim whitespace; retain original meaning.",
        "review_content": "Trim whitespace; add has_review indicator.",
        "img_link": "Retain as-is.",
        "product_link": "Retain as-is.",
    }

    for col in df.columns:
        null_count = int(df[col].isna().sum())
        null_pct = round((null_count / total_rows) * 100, 4) if total_rows else 0.0

        non_null = df[col].dropna().astype(str)
        whitespace_only = int(non_null.str.strip().eq("").sum())
        placeholder_count = int(
            non_null.str.strip().str.lower().isin(COMMON_PLACEHOLDERS).sum()
        )

        records.append(
            {
                "column_name": col,
                "missing_count": null_count,
                "missing_percentage": null_pct,
                "whitespace_only_count": whitespace_only,
                "placeholder_count": placeholder_count,
                "dtype": str(df[col].dtype),
                "recommended_handling_method": handling_recommendations.get(
                    col, "Inspect and handle according to domain rules."
                ),
            }
        )

    return pd.DataFrame(records)


def inspect_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Generate a comprehensive initial profiling dictionary for the raw dataset."""
    memory_bytes = int(df.memory_usage(deep=True).sum())

    malformed_rating_mask = pd.to_numeric(df["rating"], errors="coerce").isna()
    malformed_ratings = df.loc[
        malformed_rating_mask, ["product_id", "product_name", "rating", "rating_count"]
    ].copy()

    profile: dict[str, Any] = {
        "shape": df.shape,
        "columns": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "memory_bytes": memory_bytes,
        "memory_mb": round(memory_bytes / (1024 * 1024), 4),
        "nunique": df.nunique(dropna=True).to_dict(),
        "head_10": df.head(10),
        "tail_10": df.tail(10),
        "describe_all": df.describe(include="all"),
        "missing_table": build_missing_value_table(df),
        "exact_duplicates": int(df.duplicated().sum()),
        "repeated_product_id": int(df.duplicated(subset=["product_id"]).sum()),
        "repeated_review_id": int(df.duplicated(subset=["review_id"]).sum()),
        "repeated_product_review_pair": int(
            df.duplicated(subset=["product_id", "review_id"]).sum()
        ),
        "malformed_ratings": malformed_ratings,
    }
    return profile
