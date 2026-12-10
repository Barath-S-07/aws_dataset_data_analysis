"""Visualization suite generating all 12 high-resolution EDA charts."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns

logger = logging.getLogger(__name__)

sns.set_theme(style="whitegrid", context="notebook", palette="deep")
DPI = 300


def _save_fig(fig: plt.Figure, output_dir: Path, filename: str) -> Path:
    """Save figure at high resolution and close to free memory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved chart: %s", path)
    return path


def _truncate_label(text: str, max_len: int = 42) -> str:
    """Truncate long product names for readable axis labels."""
    s = str(text)
    return s if len(s) <= max_len else s[: max_len - 3] + "..."


def plot_missing_values(missing_table: pd.DataFrame, output_dir: Path) -> Path:
    """1. Missing values percentage bar chart (pre-cleaning raw dataset)."""
    df_plot = missing_table.sort_values("missing_percentage", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#d62728" if v > 0 else "#4c72b0" for v in df_plot["missing_percentage"]]
    bars = ax.barh(df_plot["column_name"], df_plot["missing_percentage"], color=colors)

    for bar, count in zip(bars, df_plot["missing_count"]):
        w = bar.get_width()
        ax.text(
            w + 0.005,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.3f}% ({count})",
            va="center",
            fontsize=8.5,
        )

    ax.set_title("Missing Values Percentage by Column (Raw Dataset)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Missing Percentage (%)")
    ax.set_ylabel("Column")
    ax.set_xlim(0, max(df_plot["missing_percentage"].max() * 1.45, 0.25))
    return _save_fig(fig, output_dir, "01_missing_values_bar.png")


def plot_product_count_by_category(df: pd.DataFrame, output_dir: Path) -> Path:
    """2. Product count by main category."""
    counts = df["main_category"].value_counts().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(counts.index, counts.values, color=sns.color_palette("viridis", len(counts)))
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 5, bar.get_y() + bar.get_height() / 2, f"{int(w):,}", va="center", fontsize=9)
    ax.set_title("Product Listing Count by Main Category", fontsize=13, fontweight="bold")
    ax.set_xlabel("Number of Listings")
    ax.set_ylabel("Main Category")
    ax.set_xlim(0, counts.max() * 1.15)
    return _save_fig(fig, output_dir, "02_product_count_by_main_category.png")


def plot_actual_price_distribution(df: pd.DataFrame, output_dir: Path) -> Path:
    """3. Actual price distribution (linear up to 95th percentile + log10 view)."""
    prices = df["actual_price"].dropna()
    p95 = prices.quantile(0.95)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sns.histplot(prices[prices <= p95], bins=35, kde=True, ax=axes[0], color="#2b5c8f")
    axes[0].axvline(prices.median(), color="red", linestyle="--", label=f"Median: ₹{prices.median():,.0f}")
    axes[0].axvline(prices.mean(), color="orange", linestyle="-.", label=f"Mean: ₹{prices.mean():,.0f}")
    axes[0].set_title("Actual Price Distribution (<= 95th Percentile)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Actual Price (INR ₹)")
    axes[0].set_ylabel("Count")
    axes[0].legend()

    sns.histplot(np.log10(prices[prices > 0]), bins=30, kde=True, ax=axes[1], color="#1f77b4")
    axes[1].set_title("Actual Price Distribution (Log10 Scale - All Products)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("log10(Actual Price in INR ₹)")
    axes[1].set_ylabel("Count")

    fig.suptitle("Actual Price (MRP) Distribution", fontsize=13, fontweight="bold", y=1.02)
    return _save_fig(fig, output_dir, "03_actual_price_distribution.png")


def plot_discounted_price_distribution(df: pd.DataFrame, output_dir: Path) -> Path:
    """4. Discounted price distribution (<= 95th percentile + log10 view)."""
    prices = df["discounted_price"].dropna()
    p95 = prices.quantile(0.95)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sns.histplot(prices[prices <= p95], bins=35, kde=True, ax=axes[0], color="#2ca02c")
    axes[0].axvline(prices.median(), color="red", linestyle="--", label=f"Median: ₹{prices.median():,.0f}")
    axes[0].axvline(prices.mean(), color="orange", linestyle="-.", label=f"Mean: ₹{prices.mean():,.0f}")
    axes[0].set_title("Discounted Price Distribution (<= 95th Percentile)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Discounted Price (INR ₹)")
    axes[0].set_ylabel("Count")
    axes[0].legend()

    sns.histplot(np.log10(prices[prices > 0]), bins=30, kde=True, ax=axes[1], color="#288c5b")
    axes[1].set_title("Discounted Price Distribution (Log10 Scale - All Products)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("log10(Discounted Price in INR ₹)")
    axes[1].set_ylabel("Count")

    fig.suptitle("Discounted Selling Price Distribution", fontsize=13, fontweight="bold", y=1.02)
    return _save_fig(fig, output_dir, "04_discounted_price_distribution.png")


def plot_discount_percentage_distribution(df: pd.DataFrame, output_dir: Path) -> Path:
    """5. Discount percentage distribution."""
    disc = df["discount_percentage"].dropna()
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(disc, bins=25, kde=True, ax=ax, color="#ff7f0e")
    ax.axvline(disc.median(), color="red", linestyle="--", label=f"Median: {disc.median():.1f}%")
    ax.axvline(disc.mean(), color="navy", linestyle="-.", label=f"Mean: {disc.mean():.1f}%")
    ax.set_title("Discount Percentage Distribution", fontsize=13, fontweight="bold")
    ax.set_xlabel("Discount Percentage (%)")
    ax.set_ylabel("Number of Listings")
    ax.legend()
    return _save_fig(fig, output_dir, "05_discount_percentage_distribution.png")


def plot_ratings_distribution(df: pd.DataFrame, output_dir: Path) -> Path:
    """6. Ratings distribution."""
    ratings = df["rating"].dropna()
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(ratings, bins=22, kde=True, ax=ax, color="#9467bd")
    ax.axvline(ratings.median(), color="red", linestyle="--", label=f"Median: {ratings.median():.2f}")
    ax.axvline(ratings.mean(), color="navy", linestyle="-.", label=f"Mean: {ratings.mean():.2f}")
    ax.set_title("Product Rating Distribution (Scale: 0 to 5)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Rating")
    ax.set_ylabel("Number of Listings")
    ax.set_xlim(1.5, 5.1)
    ax.legend()
    return _save_fig(fig, output_dir, "06_ratings_distribution.png")


def plot_top10_products_by_rating_count(df: pd.DataFrame, output_dir: Path) -> Path:
    """7. Top 10 products by rating count."""
    top10 = (
        df.dropna(subset=["rating_count"])
        .sort_values("rating_count", ascending=False)
        .drop_duplicates(subset=["product_id"])
        .head(10)
        .sort_values("rating_count", ascending=True)
    )
    labels = [_truncate_label(n, 45) for n in top10["product_name"]]

    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.barh(labels, top10["rating_count"].astype(int), color=sns.color_palette("mako", len(top10)))
    for bar, rating in zip(bars, top10["rating"]):
        w = bar.get_width()
        ax.text(w + 4000, bar.get_y() + bar.get_height() / 2, f"{int(w):,} (Rating: {rating:.1f})", va="center", fontsize=8.5)
    ax.set_title("Top 10 Unique Products by Customer Rating Count", fontsize=13, fontweight="bold")
    ax.set_xlabel("Rating Count")
    ax.set_ylabel("Product")
    ax.xaxis.set_major_formatter(mtick.StrMethodFormatter("{x:,.0f}"))
    ax.set_xlim(0, top10["rating_count"].max() * 1.22)
    return _save_fig(fig, output_dir, "07_top10_products_by_rating_count.png")


def plot_avg_discount_by_category(df: pd.DataFrame, output_dir: Path) -> Path:
    """8. Average discount percentage by main category."""
    cat_disc = (
        df.groupby("main_category", as_index=False)["discount_percentage"]
        .mean()
        .sort_values("discount_percentage", ascending=True)
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(cat_disc["main_category"], cat_disc["discount_percentage"], color=sns.color_palette("flare", len(cat_disc)))
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.8, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=9)
    ax.set_title("Average Discount Percentage by Main Category", fontsize=13, fontweight="bold")
    ax.set_xlabel("Average Discount (%)")
    ax.set_ylabel("Main Category")
    ax.set_xlim(0, min(100, cat_disc["discount_percentage"].max() * 1.18))
    return _save_fig(fig, output_dir, "08_avg_discount_by_category.png")


def plot_actual_vs_discounted_price(df: pd.DataFrame, output_dir: Path) -> Path:
    """9. Actual vs discounted price scatter plot."""
    valid = df.dropna(subset=["actual_price", "discounted_price"])
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.scatterplot(
        data=valid,
        x="actual_price",
        y="discounted_price",
        hue="discount_percentage",
        palette="viridis",
        alpha=0.65,
        s=40,
        ax=ax,
    )
    max_val = max(valid["actual_price"].max(), valid["discounted_price"].max())
    ax.plot([0, max_val], [0, max_val], color="red", linestyle="--", linewidth=1.2, label="No Discount (y = x)")
    ax.set_title("Actual Price vs. Discounted Price (INR ₹)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Actual Price (INR ₹)")
    ax.set_ylabel("Discounted Price (INR ₹)")
    ax.xaxis.set_major_formatter(mtick.StrMethodFormatter("₹{x:,.0f}"))
    ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("₹{x:,.0f}"))
    ax.legend(title="Discount % / Ref")
    return _save_fig(fig, output_dir, "09_actual_vs_discounted_price_scatter.png")


def plot_discount_vs_rating(df: pd.DataFrame, output_dir: Path) -> Path:
    """10. Discount percentage vs rating scatter plot."""
    valid = df.dropna(subset=["discount_percentage", "rating"])
    spearman_r = valid["discount_percentage"].corr(valid["rating"], method="spearman")

    fig, ax = plt.subplots(figsize=(9, 6))
    sns.scatterplot(
        data=valid,
        x="discount_percentage",
        y="rating",
        alpha=0.5,
        color="#1f77b4",
        s=38,
        ax=ax,
    )
    sns.regplot(
        data=valid,
        x="discount_percentage",
        y="rating",
        scatter=False,
        color="red",
        line_kws={"linewidth": 1.8},
        ax=ax,
    )
    ax.plot([], [], color="red", linewidth=1.8, label=f"Linear Trend (Spearman r = {spearman_r:.3f})")
    ax.set_title("Discount Percentage vs. Product Rating", fontsize=13, fontweight="bold")
    ax.set_xlabel("Discount Percentage (%)")
    ax.set_ylabel("Product Rating (0-5)")
    ax.set_ylim(1.8, 5.2)
    ax.legend()
    return _save_fig(fig, output_dir, "10_discount_vs_rating_scatter.png")


def plot_correlation_heatmap(spearman_corr: pd.DataFrame, output_dir: Path) -> Path:
    """11. Correlation heatmap (Spearman rank correlation)."""
    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(spearman_corr, dtype=bool), k=1)
    sns.heatmap(
        spearman_corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Spearman Rank Correlation Heatmap (Numerical Features)", fontsize=13, fontweight="bold")
    return _save_fig(fig, output_dir, "11_correlation_heatmap.png")


def plot_numerical_boxplots(df: pd.DataFrame, output_dir: Path) -> Path:
    """12. Numerical-feature box plots for outlier visualization."""
    features = [
        ("actual_price", "Actual Price (INR ₹, log scale)", True),
        ("discounted_price", "Discounted Price (INR ₹, log scale)", True),
        ("discount_percentage", "Discount Percentage (%)", False),
        ("rating", "Product Rating (0-5)", False),
        ("rating_count", "Rating Count (log scale)", True),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes_flat = axes.ravel()

    for idx, (col, title, use_log) in enumerate(features):
        ax = axes_flat[idx]
        s = df[col].dropna().astype(float)
        sns.boxplot(x=s, ax=ax, color="#5c8ab8")
        if use_log:
            ax.set_xscale("log")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("")

    axes_flat[-1].axis("off")
    fig.suptitle("Outlier Inspection: Numerical Feature Box Plots", fontsize=13, fontweight="bold", y=1.01)
    return _save_fig(fig, output_dir, "12_numerical_boxplots.png")


def generate_all_charts(
    df_clean: pd.DataFrame,
    missing_table: pd.DataFrame,
    spearman_corr: pd.DataFrame,
    output_dir: str | Path,
) -> list[Path]:
    """Generate all 12 required EDA charts and return their file paths."""
    out_path = Path(output_dir)
    paths = [
        plot_missing_values(missing_table, out_path),
        plot_product_count_by_category(df_clean, out_path),
        plot_actual_price_distribution(df_clean, out_path),
        plot_discounted_price_distribution(df_clean, out_path),
        plot_discount_percentage_distribution(df_clean, out_path),
        plot_ratings_distribution(df_clean, out_path),
        plot_top10_products_by_rating_count(df_clean, out_path),
        plot_avg_discount_by_category(df_clean, out_path),
        plot_actual_vs_discounted_price(df_clean, out_path),
        plot_discount_vs_rating(df_clean, out_path),
        plot_correlation_heatmap(spearman_corr, out_path),
        plot_numerical_boxplots(df_clean, out_path),
    ]
    return paths
