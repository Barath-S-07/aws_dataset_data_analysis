"""HTTP server for the Amazon AI-Powered Business Intelligence Dashboard."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import pandas as pd

DASHBOARD_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DASHBOARD_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.business_intelligence import (
    compute_category_summary,
    compute_peer_price_benchmarks,
    generate_ai_recommendations,
)
from src.data_analysis import (
    compute_hypothesis_tests,
    compute_segment_analysis,
    detect_outliers_iqr,
)
from src.data_inspection import build_missing_value_table, load_raw_data
from src.nlp_intelligence import enrich_with_nlp

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

RAW_CSV = PROJECT_ROOT / "data" / "raw" / "amazon.csv"
CLEANED_CSV = PROJECT_ROOT / "data" / "processed" / "amazon_cleaned.csv"
CLEANING_SUMMARY_CSV = PROJECT_ROOT / "outputs" / "cleaning_summary.csv"

KEEP_COLS = [
    "product_id",
    "product_name",
    "category",
    "main_category",
    "sub_category",
    "category_depth",
    "actual_price",
    "discounted_price",
    "discount_percentage",
    "discount_amount",
    "rating",
    "rating_count",
    "review_text_length",
    "review_title",
    "review_content",
    "img_link",
    "product_link",
    "has_discount_discrepancy",
    "sentiment_pos",
    "sentiment_neg",
    "sentiment_neu",
    "sentiment_compound",
    "sentiment_label",
    "complaint_themes",
    "complaint_count",
    "has_complaint",
    "investigation_priority",
    "peer_median_price",
    "price_vs_peers_pct",
]


def _df_to_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return df.astype(object).where(pd.notna(df), None).to_dict(orient="records")


def build_app_state() -> dict[str, Any]:
    """Load cleaned dataset, run NLP & BI enrichment, and prepare cached state."""
    df_clean = pd.read_csv(CLEANED_CSV)
    df_nlp, nlp_summary = enrich_with_nlp(df_clean)
    df_enriched = compute_peer_price_benchmarks(df_nlp)
    recs_df = generate_ai_recommendations(df_enriched)
    outliers_df = detect_outliers_iqr(df_enriched)
    hypothesis_df = compute_hypothesis_tests(df_enriched)
    segments = compute_segment_analysis(df_enriched)

    cleaning_summary = (
        pd.read_csv(CLEANING_SUMMARY_CSV).to_dict(orient="records")
        if CLEANING_SUMMARY_CSV.exists()
        else []
    )

    missing_table = []
    if RAW_CSV.exists():
        df_raw = load_raw_data(RAW_CSV)
        missing_table = _df_to_records(build_missing_value_table(df_raw))

    cleaning_actions = [
        {
            "step": "1. Deduplication",
            "action": "Removed 104 confirmed redundant (product_id, review_id) cross-category scrape rows; retained 1,361 rows (1,351 unique product_ids).",
            "rationale": "Exact row duplicates were 0 because product_link/category varied; repeated product_id without identical review_id were preserved.",
        },
        {
            "step": "2. Currency & Price Parsing",
            "action": "Extracted '₹' -> currency='INR', stripped commas/symbols, converted actual_price and discounted_price to float64.",
            "rationale": "Preserves monetary unit metadata while enabling vectorized arithmetic.",
        },
        {
            "step": "3. Rating & Count Validation",
            "action": "Coerced 1 malformed rating ('|' on B08L12N5H1) to NaN; converted rating_count to nullable Int64 keeping 2 missing values as <NA>.",
            "rationale": "Never fabricate ratings or replace missing counts with 0.",
        },
        {
            "step": "4. Bundled Review Alignment Check",
            "action": f"Validated comma-split alignment across review_id, review_title, and review_content ({nlp_summary['alignment_report']['exact_all_three_aligned']}/{len(df_enriched)} exact 3-way match).",
            "rationale": "Internal commas in review text prevent 1:1 naive splitting; NLP runs safely at the product review-bundle level.",
        },
    ]

    cols = [c for c in KEEP_COLS if c in df_enriched.columns]
    payload = {
        "records": _df_to_records(df_enriched[cols]),
        "recommendations": _df_to_records(recs_df),
        "nlp_summary": nlp_summary,
        "outliers_summary": _df_to_records(outliers_df),
        "hypothesis_tests": _df_to_records(hypothesis_df),
        "price_tiers": _df_to_records(segments["price_tiers"]),
        "discount_bands": _df_to_records(segments["discount_bands"]),
        "cleaning_summary": cleaning_summary,
        "missing_table": missing_table,
        "cleaning_actions": cleaning_actions,
        "total_records": len(df_enriched),
    }
    return {
        "df_enriched": df_enriched,
        "recs_df": recs_df,
        "payload_bytes": json.dumps(payload, allow_nan=False).encode("utf-8"),
    }


APP_STATE = build_app_state()


def filter_dataframe(df: pd.DataFrame, query_params: dict[str, list[str]]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply global query filters consistently to a DataFrame."""
    cat = query_params.get("category", ["ALL"])[0]
    min_rating = float(query_params.get("min_rating", ["2.0"])[0])
    min_disc = float(query_params.get("min_discount", ["0"])[0])
    search = query_params.get("q", [""])[0].strip().lower()

    mask = pd.Series(True, index=df.index)
    if cat and cat != "ALL":
        mask &= df["main_category"] == cat
    if min_rating > 2.0:
        mask &= df["rating"].notna() & (df["rating"] >= min_rating)
    if min_disc > 0:
        mask &= df["discount_percentage"].fillna(0) >= min_disc
    if search:
        mask &= (
            df["product_name"].fillna("").str.lower().str.contains(search, regex=False)
            | df["product_id"].fillna("").str.lower().str.contains(search, regex=False)
        )

    applied = {
        "category": cat,
        "min_rating": min_rating,
        "min_discount": min_disc,
        "search": search,
    }
    return df.loc[mask].copy(), applied


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub-flavored Markdown table without external dependencies."""
    if df.empty:
        return "No data in current filter."
    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in df.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def build_markdown_report(df_filt: pd.DataFrame, recs_filt: pd.DataFrame, applied: dict[str, Any]) -> str:
    """Generate a filter-aware executive business analysis report in Markdown."""
    uniq = df_filt["product_id"].nunique()
    avg_r = df_filt["rating"].mean()
    avg_p = df_filt["discounted_price"].mean()
    med_p = df_filt["discounted_price"].median()
    avg_d = df_filt["discount_percentage"].mean()
    comp_rate = df_filt["has_complaint"].mean() * 100 if len(df_filt) else 0.0
    pos_rate = (df_filt["sentiment_label"] == "Positive").mean() * 100 if len(df_filt) else 0.0
    neg_rate = (df_filt["sentiment_label"] == "Negative").mean() * 100 if len(df_filt) else 0.0

    cat_df = compute_category_summary(df_filt) if len(df_filt) else pd.DataFrame()
    top_recs = recs_filt.head(10) if len(recs_filt) else pd.DataFrame()

    lines = [
        "# Amazon AI-Powered Business Intelligence Report",
        f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"**Dataset:** Kaggle Amazon Sales Dataset (`amazon_cleaned.csv`, Currency: INR ₹)",
        f"**Applied Filters:** Category=`{applied['category']}`, Min Rating=`{applied['min_rating']}`, Min Discount=`{applied['min_discount']}%`, Search=`{applied['search'] or 'None'}`",
        "",
        "## 1. Executive KPIs (Filtered Scope)",
        f"- **Product Listings:** {len(df_filt):,} ({uniq:,} unique product IDs)",
        f"- **Average Rating:** {avg_r:.2f} / 5.0" if pd.notna(avg_r) else "- **Average Rating:** N/A",
        f"- **Average Selling Price:** ₹{avg_p:,.2f} (Median: ₹{med_p:,.2f})" if pd.notna(avg_p) else "- **Average Selling Price:** N/A",
        f"- **Average Discount:** {avg_d:.1f}%" if pd.notna(avg_d) else "- **Average Discount:** N/A",
        f"- **Positive Sentiment Bundles:** {pos_rate:.1f}% | **Negative Sentiment Bundles:** {neg_rate:.1f}%",
        f"- **Listings with Complaint Signals:** {comp_rate:.1f}% *(signals requiring investigation, not verified defects)*",
        "",
        "## 2. Category Performance Summary",
        _df_to_markdown(cat_df),
        "",
        "## 3. Top AI Business Recommendations",
    ]
    if not top_recs.empty:
        for _, r in top_recs.iterrows():
            lines.append(
                f"- **[{r['priority']}] {r['rule_triggered']}** — `{r['product_id']}` ({r['product_name'][:70]}): "
                f"Rating {r['rating']}, Discount {r['discount_percentage']}%. *Reason:* {r['reason']} *Action:* {r['suggested_action']}"
            )
    else:
        lines.append("No recommendations matched the current filter criteria.")

    lines.extend([
        "",
        "## 4. Data Integrity Notice",
        "- Product listing counts do not represent actual market share or unit sales volume.",
        "- Profit and optimal pricing cannot be calculated because product cost and transaction data are unavailable.",
        "- Recommendations are evidence-based decision support signals and do not guarantee increased sales or profit.",
    ])
    return "\n".join(lines)


class DashboardHandler(SimpleHTTPRequestHandler):
    """Serve static dashboard UI, /api/data JSON, and filter-aware export endpoints."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, directory=str(DASHBOARD_DIR), **kwargs)

    def _send_bytes(self, content: bytes, content_type: str, filename: str | None = None) -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-cache")
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path == "/api/data":
            self._send_bytes(APP_STATE["payload_bytes"], "application/json; charset=utf-8")
            return

        if path.startswith("/api/export/"):
            df_filt, applied = filter_dataframe(APP_STATE["df_enriched"], qs)
            filtered_pids = set(df_filt["product_id"].unique())
            recs_filt = APP_STATE["recs_df"][APP_STATE["recs_df"]["product_id"].isin(filtered_pids)].copy()

            if path == "/api/export/products.csv":
                csv_bytes = df_filt[KEEP_COLS].to_csv(index=False).encode("utf-8")
                self._send_bytes(csv_bytes, "text/csv; charset=utf-8", "amazon_filtered_products.csv")
                return
            if path == "/api/export/categories.csv":
                cat_df = compute_category_summary(df_filt) if len(df_filt) else pd.DataFrame()
                self._send_bytes(cat_df.to_csv(index=False).encode("utf-8"), "text/csv; charset=utf-8", "amazon_category_analysis.csv")
                return
            if path == "/api/export/sentiment.csv":
                sent_cols = [
                    "product_id", "product_name", "main_category", "rating", "rating_count",
                    "sentiment_label", "sentiment_compound", "sentiment_pos", "sentiment_neg",
                    "complaint_themes", "complaint_count", "investigation_priority",
                ]
                self._send_bytes(df_filt[sent_cols].to_csv(index=False).encode("utf-8"), "text/csv; charset=utf-8", "amazon_sentiment_results.csv")
                return
            if path == "/api/export/recommendations.csv":
                self._send_bytes(recs_filt.to_csv(index=False).encode("utf-8"), "text/csv; charset=utf-8", "amazon_ai_recommendations.csv")
                return
            if path == "/api/export/report.md":
                md_text = build_markdown_report(df_filt, recs_filt, applied)
                self._send_bytes(md_text.encode("utf-8"), "text/markdown; charset=utf-8", "amazon_bi_report.md")
                return

        if path == "/" or path == "":
            self.path = "/index.html"
        else:
            self.path = path
        super().do_GET()

    def log_message(self, format: str, *args: Any) -> None:
        logger.info("%s - %s", self.address_string(), format % args)


def main(host: str = "127.0.0.1", port: int = 8501) -> None:
    """Start the BI dashboard server."""
    server = ThreadingHTTPServer((host, port), DashboardHandler)
    logger.info("Amazon AI BI Dashboard running at http://localhost:%d", port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down dashboard server.")
        server.server_close()


if __name__ == "__main__":
    main()
