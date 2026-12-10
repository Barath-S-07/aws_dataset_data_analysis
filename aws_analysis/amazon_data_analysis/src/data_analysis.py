"""Statistical analysis, outlier detection, and exploratory data analysis utilities."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

ANALYSIS_NUMERIC_COLS = [
    "actual_price",
    "discounted_price",
    "discount_percentage",
    "discount_amount",
    "rating",
    "rating_count",
    "review_text_length",
    "product_name_length",
]


def compute_statistical_summary(
    df: pd.DataFrame,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """Compute comprehensive descriptive statistics for key numerical columns."""
    cols = columns or [c for c in ANALYSIS_NUMERIC_COLS if c in df.columns]
    rows: list[dict[str, Any]] = []

    for col in cols:
        s = df[col].dropna().astype(float)
        if s.empty:
            continue
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        mode_vals = s.mode()
        mode_val = float(mode_vals.iloc[0]) if not mode_vals.empty else np.nan

        rows.append(
            {
                "feature": col,
                "count": int(s.count()),
                "mean": round(float(s.mean()), 4),
                "median": round(float(s.median()), 4),
                "mode": round(mode_val, 4),
                "std": round(float(s.std()), 4),
                "variance": round(float(s.var()), 4),
                "min": round(float(s.min()), 4),
                "q1_25": round(q1, 4),
                "q3_75": round(q3, 4),
                "iqr": round(q3 - q1, 4),
                "max": round(float(s.max()), 4),
                "skewness": round(float(s.skew()), 4),
            }
        )

    return pd.DataFrame(rows)


def detect_outliers_iqr(
    df: pd.DataFrame,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """Detect outliers using the 1.5*IQR rule without automatic deletion."""
    cols = columns or [
        "discounted_price",
        "actual_price",
        "discount_percentage",
        "rating",
        "rating_count",
    ]

    interpretations = {
        "discounted_price": "Valid extreme observation (premium electronics/TVs/appliances).",
        "actual_price": "Valid extreme observation (high-MRP electronics/appliances).",
        "discount_percentage": "Valid market characteristic (clearance/flash-sale pricing).",
        "rating": "Valid low-rating tail (dissatisfied customer reviews).",
        "rating_count": "Valid extreme observation (mass-market bestsellers/accessories).",
    }

    rows: list[dict[str, Any]] = []
    for col in cols:
        if col not in df.columns:
            continue
        s = df[col].dropna().astype(float)
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        lower_fence = q1 - 1.5 * iqr
        upper_fence = q3 + 1.5 * iqr

        outliers = s[(s < lower_fence) | (s > upper_fence)]
        rows.append(
            {
                "feature": col,
                "q1": round(q1, 2),
                "q3": round(q3, 2),
                "iqr": round(iqr, 2),
                "lower_fence": round(lower_fence, 2),
                "upper_fence": round(upper_fence, 2),
                "outlier_count": int(len(outliers)),
                "outlier_pct": round((len(outliers) / len(s)) * 100, 2) if len(s) else 0.0,
                "min_outlier": round(float(outliers.min()), 2) if not outliers.empty else np.nan,
                "max_outlier": round(float(outliers.max()), 2) if not outliers.empty else np.nan,
                "classification": interpretations.get(col, "Requires domain inspection."),
            }
        )

    return pd.DataFrame(rows)


def perform_eda(df: pd.DataFrame) -> dict[str, Any]:
    """Perform comprehensive exploratory data analysis across all required dimensions."""
    stats_summary = compute_statistical_summary(df)
    outliers_summary = detect_outliers_iqr(df)

    # Product & category analysis
    total_rows = len(df)
    unique_products = int(df["product_id"].nunique())
    main_cat_counts = df["main_category"].value_counts().reset_index()
    main_cat_counts.columns = ["main_category", "product_count"]

    top10_full_categories = df["category"].value_counts().head(10).reset_index()
    top10_full_categories.columns = ["category", "product_count"]

    # Pricing analysis
    highest_priced = df.nlargest(5, "actual_price")[
        ["product_id", "product_name", "main_category", "actual_price", "discounted_price", "discount_percentage"]
    ]
    lowest_priced = df.nsmallest(5, "discounted_price")[
        ["product_id", "product_name", "main_category", "actual_price", "discounted_price", "discount_percentage"]
    ]

    # Rating & review analysis
    highest_rated = df.dropna(subset=["rating"]).nlargest(5, ["rating", "rating_count"])[
        ["product_id", "product_name", "main_category", "rating", "rating_count"]
    ]
    lowest_rated = df.dropna(subset=["rating"]).nsmallest(5, ["rating", "rating_count"])[
        ["product_id", "product_name", "main_category", "rating", "rating_count"]
    ]
    most_reviewed = df.dropna(subset=["rating_count"]).nlargest(10, "rating_count")[
        ["product_id", "product_name", "main_category", "rating", "rating_count", "discounted_price"]
    ]

    # Discount analysis
    highest_discounts = df.nlargest(5, "discount_percentage")[
        ["product_id", "product_name", "main_category", "actual_price", "discounted_price", "discount_percentage"]
    ]
    avg_discount_by_cat = (
        df.groupby("main_category", as_index=False)
        .agg(
            product_count=("product_id", "count"),
            avg_discount_pct=("discount_percentage", "mean"),
            median_discount_pct=("discount_percentage", "median"),
            avg_actual_price=("actual_price", "mean"),
            avg_discounted_price=("discounted_price", "mean"),
            avg_rating=("rating", "mean"),
        )
        .sort_values("avg_discount_pct", ascending=False)
    )

    # Correlations
    corr_cols = [
        "actual_price",
        "discounted_price",
        "discount_percentage",
        "discount_amount",
        "rating",
        "rating_count",
        "review_text_length",
        "product_name_length",
    ]
    pearson_corr = df[corr_cols].astype(float).corr(method="pearson")
    spearman_corr = df[corr_cols].astype(float).corr(method="spearman")

    return {
        "total_rows": total_rows,
        "unique_products": unique_products,
        "stats_summary": stats_summary,
        "outliers_summary": outliers_summary,
        "main_category_counts": main_cat_counts,
        "top10_full_categories": top10_full_categories,
        "highest_priced": highest_priced,
        "lowest_priced": lowest_priced,
        "highest_rated": highest_rated,
        "lowest_rated": lowest_rated,
        "most_reviewed": most_reviewed,
        "highest_discounts": highest_discounts,
        "avg_discount_by_category": avg_discount_by_cat,
        "pearson_corr": pearson_corr,
        "spearman_corr": spearman_corr,
    }


def export_analysis_summary(
    eda_results: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Export statistical summary table to CSV."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    eda_results["stats_summary"].to_csv(path, index=False)
    logger.info("Exported analysis summary to %s", path)
    return path
