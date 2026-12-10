"""End-to-end reproducible runner for the Amazon Product Data Analysis pipeline."""

from __future__ import annotations

import logging
from pathlib import Path
import sys

# Ensure project root is on sys.path when executed directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_analysis import export_analysis_summary, perform_eda
from src.data_cleaning import run_cleaning_pipeline, validate_cleaned_data
from src.data_inspection import inspect_dataset, load_raw_data
from src.data_transformation import run_transformation_pipeline
from src.visualization import generate_all_charts

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    """Execute the complete data inspection, cleaning, transformation, EDA, and chart pipeline."""
    raw_path = PROJECT_ROOT / "data" / "raw" / "amazon.csv"
    cleaned_path = PROJECT_ROOT / "data" / "processed" / "amazon_cleaned.csv"
    cleaning_summary_path = PROJECT_ROOT / "outputs" / "cleaning_summary.csv"
    analysis_summary_path = PROJECT_ROOT / "outputs" / "analysis_summary.csv"
    figures_dir = PROJECT_ROOT / "outputs" / "figures"

    # 1. Inspect
    df_raw = load_raw_data(raw_path)
    profile = inspect_dataset(df_raw)

    # 2. Clean & Validate
    df_clean, cleaning_meta = run_cleaning_pipeline(df_raw)
    cleaning_comparison = validate_cleaned_data(df_raw, df_clean)
    cleaning_summary_path.parent.mkdir(parents=True, exist_ok=True)
    cleaning_comparison.to_csv(cleaning_summary_path, index=False)

    # 3. Transform & Standardize
    df_transformed = run_transformation_pipeline(df_clean)
    cleaned_path.parent.mkdir(parents=True, exist_ok=True)
    df_transformed.to_csv(cleaned_path, index=False)
    logger.info("Saved cleaned dataset to %s with shape %s", cleaned_path, df_transformed.shape)

    # 4. Analyze
    eda_results = perform_eda(df_transformed)
    export_analysis_summary(eda_results, analysis_summary_path)

    # 5. Visualize
    chart_paths = generate_all_charts(
        df_transformed,
        profile["missing_table"],
        eda_results["spearman_corr"],
        figures_dir,
    )

    logger.info("Pipeline completed successfully. Generated %d charts.", len(chart_paths))


if __name__ == "__main__":
    main()
