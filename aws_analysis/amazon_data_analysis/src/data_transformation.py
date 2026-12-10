"""Feature engineering, category parsing, standardization, and scaling utilities."""

from __future__ import annotations

import logging
import re

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

logger = logging.getLogger(__name__)


def _format_category_label(label: str) -> str:
    """Insert spaces around '&' in concatenated category labels for readability."""
    if pd.isna(label):
        return label
    return re.sub(r"\s*&\s*", " & ", str(label).strip())


def parse_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Parse pipe-delimited category hierarchy while preserving original category column."""
    out = df.copy()
    splits = out["category"].astype(str).str.split("|")
    out["category_depth"] = splits.str.len()
    out["main_category_raw"] = splits.str[0].str.strip()
    out["main_category"] = out["main_category_raw"].apply(_format_category_label)
    out["sub_category"] = splits.apply(
        lambda parts: _format_category_label(parts[1]) if len(parts) > 1 else _format_category_label(parts[0])
    )
    out = out.drop(columns=["main_category_raw"])
    logger.info(
        "Parsed categories into %d unique main categories.",
        out["main_category"].nunique(),
    )
    return out


def create_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Create justified analytical variables and consistency flags."""
    out = df.copy()

    out["discount_amount"] = (out["actual_price"] - out["discounted_price"]).round(2)
    out["price_difference"] = out["discount_amount"]

    valid_actual = out["actual_price"].notna() & (out["actual_price"] > 0)
    out["calculated_discount_percentage"] = np.where(
        valid_actual,
        ((out["actual_price"] - out["discounted_price"]) / out["actual_price"]) * 100.0,
        np.nan,
    ).round(2)

    out["discount_discrepancy_pct"] = (
        out["calculated_discount_percentage"] - out["discount_percentage"]
    ).abs().round(2)
    out["has_discount_discrepancy"] = out["discount_discrepancy_pct"] > 1.0
    out["is_price_consistent"] = out["actual_price"] >= out["discounted_price"]

    out["review_text_length"] = (
        out["review_content"].fillna("").astype(str).str.len()
    )
    out["product_name_length"] = (
        out["product_name"].fillna("").astype(str).str.len()
    )
    out["review_count_in_row"] = (
        out["review_id"]
        .fillna("")
        .astype(str)
        .apply(lambda s: len([x for x in s.split(",") if x.strip()]))
    )

    logger.info(
        "Created derived columns. Discount discrepancies (>1pp): %d rows.",
        int(out["has_discount_discrepancy"].sum()),
    )
    return out


def standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize all column names to lowercase snake_case."""
    out = df.copy()
    out.columns = [
        re.sub(r"[^a-z0-9]+", "_", col.strip().lower()).strip("_")
        for col in out.columns
    ]
    return out


def apply_statistical_scaling(
    df: pd.DataFrame,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """Demonstrate Z-score standardization and Min-Max normalization without altering originals."""
    out = df.copy()
    target_cols = columns or [
        "actual_price",
        "discounted_price",
        "discount_percentage",
        "rating",
        "rating_count",
    ]

    z_scaler = StandardScaler()
    mm_scaler = MinMaxScaler()

    for col in target_cols:
        if col not in out.columns:
            continue
        valid_mask = out[col].notna()
        values = out.loc[valid_mask, [col]].astype(float)
        if values.empty:
            continue

        out[f"{col}_zscore"] = np.nan
        out[f"{col}_minmax"] = np.nan
        out.loc[valid_mask, f"{col}_zscore"] = z_scaler.fit_transform(values).ravel()
        out.loc[valid_mask, f"{col}_minmax"] = mm_scaler.fit_transform(values).ravel()

    logger.info("Applied StandardScaler and MinMaxScaler to %s.", target_cols)
    return out


def run_transformation_pipeline(df_clean: pd.DataFrame) -> pd.DataFrame:
    """Execute category parsing, derived feature creation, standardization, and scaling."""
    df_t = parse_categories(df_clean)
    df_t = create_derived_columns(df_t)
    df_t = standardize_column_names(df_t)
    df_t = apply_statistical_scaling(df_t)
    return df_t
