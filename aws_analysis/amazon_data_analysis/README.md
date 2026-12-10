# Amazon Product Data Analysis

End-to-end, reproducible Exploratory Data Analysis (EDA) and Data Quality Engineering project built on the Kaggle Amazon Sales Dataset (`amazon.csv`), complete with modular Python scripts, an executed Jupyter Notebook, 12 high-resolution visualizations, a business analysis report, and an interactive local web dashboard.

## Project Structure

```text
amazon_data_analysis/
├── dashboard/
│   ├── index.html                 # Interactive DATAMERU-style web dashboard
│   └── server.py                  # Local HTTP server (http://localhost:8501)
├── data/
│   ├── raw/
│   │   └── amazon.csv             # Raw Kaggle dataset (untouched)
│   └── processed/
│       └── amazon_cleaned.csv     # Cleaned, validated & enriched dataset
├── notebooks/
│   └── amazon_eda.ipynb           # Fully executed Jupyter Notebook
├── outputs/
│   ├── figures/                   # 12 high-resolution (300 DPI) PNG charts
│   ├── cleaning_summary.csv       # Before-vs-after data quality metrics
│   └── analysis_summary.csv       # Descriptive statistics summary table
├── reports/
│   └── amazon_analysis_report.md  # Full business & technical analysis report
├── src/
│   ├── data_inspection.py         # Profiling, missing values & placeholder checks
│   ├── data_cleaning.py           # Deduplication, type conversion & assertions
│   ├── data_transformation.py     # Category parsing, derived features & scaling
│   ├── data_analysis.py           # Statistical summary, IQR outliers & EDA
│   ├── visualization.py           # 12 Matplotlib/Seaborn charts
│   └── run_pipeline.py            # End-to-end pipeline runner
├── requirements.txt
└── README.md
```

## Setup & Installation

```bash
cd amazon_data_analysis
pip install -r requirements.txt
```

Ensure `amazon.csv` is placed in `data/raw/amazon.csv`.

## Execution

### 1. Run the End-to-End Data Pipeline
```bash
python src/run_pipeline.py
```
This validates and cleans the raw data, writes `data/processed/amazon_cleaned.csv`, exports `outputs/cleaning_summary.csv` and `outputs/analysis_summary.csv`, and generates all 12 charts in `outputs/figures/`.

### 2. Execute the Jupyter Notebook
```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/amazon_eda.ipynb
```

### 3. Launch the Interactive Dashboard
```bash
python dashboard/server.py
```
Open **http://localhost:8501** in your browser to explore interactive category filters, rating/discount sliders, category drill-down, and data quality metrics.
