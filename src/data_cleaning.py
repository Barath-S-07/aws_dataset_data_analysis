"""Data cleaning and quality validation utilities for the Amazon dataset."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

CURRENCY_MAP = {
    "₹": "INR",
    "$": "USD",
    "€": "EUR",
    "£": "GBP",
}


def clean_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Report duplicate diagnostics and remove confirmed redundant (product_id, review_id) rows."""
    exact_dups = int(df.duplicated().sum())
    repeated_pid = int(df.duplicated(subset=["product_id"]).sum())
    repeated_rid = int(df.duplicated(subset=["review_id"]).sum())
    repeated_pair = int(df.duplicated(subset=["product_id", "review_id"]).sum())

    initial_count = len(df)
    df_deduped = df.drop_duplicates(
        subset=["product_id", "review_id"], keep="first"
    ).copy()
    retained_count = len(df_deduped)
    removed_count = initial_count - retained_count

    dup_stats = {
        "initial_rows": initial_count,
        "exact_duplicates": exact_dups,
        "repeated_product_id": repeated_pid,
        "repeated_review_id": repeated_rid,
        "repeated_product_review_pair": repeated_pair,
        "records_removed": removed_count,
        "records_retained": retained_count,
    }
    logger.info("Duplicate summary: %s", dup_stats)
    return df_deduped, dup_stats


def _parse_currency_column(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Extract currency symbol and parse numeric price values from a string series."""
    raw = series.astype(str).str.strip()
    symbols = raw.str.extract(r"^([^\d\s.,-]+)", expand=False).fillna("")
    numeric_str = (
        raw.str.replace(r"[^\d.]", "", regex=True)
        .replace("", np.nan)
    )
    numeric_vals = pd.to_numeric(numeric_str, errors="coerce")
    return numeric_vals, symbols


def clean_prices_and_currency(df: pd.DataFrame) -> pd.DataFrame:
    """Clean discounted_price and actual_price, preserving currency metadata."""
    out = df.copy()
    disc_vals, disc_sym = _parse_currency_column(out["discounted_price"])
    act_vals, act_sym = _parse_currency_column(out["actual_price"])

    symbol = disc_sym.where(disc_sym != "", act_sym)
    out["currency_symbol"] = symbol.replace("", np.nan)
    out["currency"] = out["currency_symbol"].map(CURRENCY_MAP).fillna("UNKNOWN")
    out["discounted_price"] = disc_vals
    out["actual_price"] = act_vals

    logger.info(
        "Cleaned prices. Currencies detected: %s",
        out["currency"].value_counts().to_dict(),
    )
    return out


def clean_discount_percentage(df: pd.DataFrame) -> pd.DataFrame:
    """Convert discount_percentage strings (e.g. '64%') to float64 in [0, 100]."""
    out = df.copy()
    cleaned = (
        out["discount_percentage"]
        .astype(str)
        .str.strip()
        .str.replace("%", "", regex=False)
        .str.strip()
    )
    out["discount_percentage"] = pd.to_numeric(cleaned, errors="coerce")
    invalid = out["discount_percentage"].dropna()
    out_of_range = invalid[(invalid < 0) | (invalid > 100)]
    if not out_of_range.empty:
        logger.warning("Found %d out-of-range discount percentages.", len(out_of_range))
    return out


def clean_rating(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert rating to float64, coercing malformed entries (e.g. '|') to NaN."""
    out = df.copy()
    raw_rating = out["rating"].astype(str).str.strip()
    numeric_rating = pd.to_numeric(raw_rating, errors="coerce")

    malformed_mask = out["rating"].notna() & numeric_rating.isna()
    malformed_records = out.loc[
        malformed_mask, ["product_id", "product_name", "rating", "rating_count"]
    ].copy()

    out["rating"] = numeric_rating
    out_of_range_mask = out["rating"].notna() & ((out["rating"] < 0) | (out["rating"] > 5))
    if out_of_range_mask.any():
        logger.warning(
            "Found %d ratings outside [0, 5]; setting to NaN.",
            int(out_of_range_mask.sum()),
        )
        out.loc[out_of_range_mask, "rating"] = np.nan

    logger.info("Coerced %d malformed rating values to NaN.", len(malformed_records))
    return out, malformed_records


def clean_rating_count(df: pd.DataFrame) -> pd.DataFrame:
    """Strip thousands separators and convert rating_count to nullable Int64."""
    out = df.copy()
    cleaned = (
        out["rating_count"]
        .where(out["rating_count"].notna(), np.nan)
        .astype(str)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    cleaned = cleaned.replace({"nan": np.nan, "None": np.nan, "": np.nan})
    numeric = pd.to_numeric(cleaned, errors="coerce")
    out["rating_count"] = numeric.astype("Int64")
    return out


def clean_text_fields(df: pd.DataFrame) -> pd.DataFrame:
    """Trim leading/trailing whitespace and collapse repeated spaces in text columns."""
    out = df.copy()
    text_cols = [
        "product_name",
        "about_product",
        "user_name",
        "review_title",
        "review_content",
    ]
    for col in text_cols:
        if col in out.columns:
            mask = out[col].notna()
            out.loc[mask, col] = (
                out.loc[mask, col]
                .astype(str)
                .str.replace(r"\s+", " ", regex=True)
                .str.strip()
            )
    return out


def add_missingness_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add explicit boolean indicator columns for missing critical or optional fields."""
    out = df.copy()
    out["has_rating"] = out["rating"].notna()
    out["has_rating_count"] = out["rating_count"].notna()
    out["has_review"] = out["review_content"].notna() & out["review_content"].astype(str).str.strip().ne("")
    return out


def run_cleaning_pipeline(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Execute the full cleaning pipeline and return cleaned DataFrame and metadata."""
    df_step, dup_stats = clean_duplicates(df_raw)
    df_step = clean_prices_and_currency(df_step)
    df_step = clean_discount_percentage(df_step)
    df_step, malformed_ratings = clean_rating(df_step)
    df_step = clean_rating_count(df_step)
    df_step = clean_text_fields(df_step)
    df_step = add_missingness_indicators(df_step)

    cleaning_meta = {
        "dup_stats": dup_stats,
        "malformed_ratings": malformed_ratings,
    }
    return df_step, cleaning_meta


def validate_cleaned_data(df_raw: pd.DataFrame, df_clean: pd.DataFrame) -> pd.DataFrame:
    """Run data quality assertions and return a before-vs-after comparison table."""
    assert pd.api.types.is_numeric_dtype(df_clean["discounted_price"]), "discounted_price must be numeric"
    assert pd.api.types.is_numeric_dtype(df_clean["actual_price"]), "actual_price must be numeric"
    assert pd.api.types.is_numeric_dtype(df_clean["discount_percentage"]), "discount_percentage must be numeric"
    assert pd.api.types.is_numeric_dtype(df_clean["rating"]), "rating must be numeric"
    assert str(df_clean["rating_count"].dtype) == "Int64", "rating_count must be Int64"

    assert (df_clean["discounted_price"].dropna() >= 0).all(), "Negative discounted_price found"
    assert (df_clean["actual_price"].dropna() >= 0).all(), "Negative actual_price found"
    assert df_clean["discount_percentage"].dropna().between(0, 100).all(), "discount_percentage out of [0, 100]"
    assert df_clean["rating"].dropna().between(0, 5).all(), "rating out of [0, 5]"
    assert (df_clean["rating_count"].dropna() >= 0).all(), "Negative rating_count found"
    assert df_clean.duplicated(subset=["product_id", "review_id"]).sum() == 0, "Duplicate (product_id, review_id) remain"
    assert (df_clean["currency"] == "INR").all(), "Unexpected currency detected"

    comparison = pd.DataFrame(
        [
            {"metric": "Row count", "before_cleaning": len(df_raw), "after_cleaning": len(df_clean)},
            {"metric": "Unique product_id", "before_cleaning": df_raw["product_id"].nunique(), "after_cleaning": df_clean["product_id"].nunique()},
            {"metric": "Exact duplicate rows", "before_cleaning": int(df_raw.duplicated().sum()), "after_cleaning": int(df_clean.duplicated().sum())},
            {"metric": "Duplicate (product_id, review_id) pairs", "before_cleaning": int(df_raw.duplicated(subset=["product_id", "review_id"]).sum()), "after_cleaning": int(df_clean.duplicated(subset=["product_id", "review_id"]).sum())},
            {"metric": "Missing rating (null or malformed)", "before_cleaning": int(pd.to_numeric(df_raw["rating"], errors="coerce").isna().sum()), "after_cleaning": int(df_clean["rating"].isna().sum())},
            {"metric": "Missing rating_count", "before_cleaning": int(df_raw["rating_count"].isna().sum()), "after_cleaning": int(df_clean["rating_count"].isna().sum())},
            {"metric": "Total null cells across 16 core columns", "before_cleaning": int(df_raw.isna().sum().sum()), "after_cleaning": int(df_clean[df_raw.columns].isna().sum().sum())},
        ]
    )
    logger.info("Data quality validation passed all assertions.")
    return comparison
