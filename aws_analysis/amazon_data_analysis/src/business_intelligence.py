"""Pricing peer-comparison, category intelligence, and AI business recommendation engine."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


def compute_peer_price_benchmarks(df: pd.DataFrame) -> pd.DataFrame:
    """Use TF-IDF cosine similarity within main_category to benchmark prices against similar products."""
    out = df.copy()
    out["peer_median_price"] = np.nan
    out["price_vs_peers_pct"] = np.nan

    for cat, idx in out.groupby("main_category").groups.items():
        if len(idx) < 3:
            med = out.loc[idx, "discounted_price"].median()
            out.loc[idx, "peer_median_price"] = med
            continue

        texts = (
            out.loc[idx, "product_name"].fillna("")
            + " "
            + out.loc[idx, "sub_category"].fillna("")
        )
        vec = TfidfVectorizer(stop_words="english", max_features=600)
        try:
            mat = vec.fit_transform(texts)
            sim = cosine_similarity(mat)
        except ValueError:
            med = out.loc[idx, "discounted_price"].median()
            out.loc[idx, "peer_median_price"] = med
            continue

        prices = out.loc[idx, "discounted_price"].to_numpy(dtype=float)
        peer_medians = []
        k = min(5, len(idx) - 1)
        for i in range(len(idx)):
            sims = sim[i].copy()
            sims[i] = -1.0  # exclude self
            top_neighbors = np.argsort(sims)[::-1][:k]
            peer_medians.append(float(np.nanmedian(prices[top_neighbors])))

        out.loc[idx, "peer_median_price"] = np.round(peer_medians, 2)

    valid_peer = out["peer_median_price"].notna() & (out["peer_median_price"] > 0)
    out.loc[valid_peer, "price_vs_peers_pct"] = (
        ((out.loc[valid_peer, "discounted_price"] - out.loc[valid_peer, "peer_median_price"])
         / out.loc[valid_peer, "peer_median_price"])
        * 100.0
    ).round(1)

    logger.info("Computed TF-IDF peer price benchmarks across %d products.", len(out))
    return out


def _extract_review_excerpt(text: str, max_len: int = 180) -> str:
    """Extract a clean, readable excerpt from actual review content."""
    if not text or not isinstance(text, str):
        return "No review text available."
    cleaned = " ".join(text.split())
    return cleaned if len(cleaned) <= max_len else cleaned[: max_len - 3] + "..."


def generate_ai_recommendations(df: pd.DataFrame) -> pd.DataFrame:
    """Generate evidence-backed business recommendations for unique products."""
    # Deduplicate by product_id (keep highest rating_count row) to avoid duplicate product entries
    unique_df = (
        df.sort_values(["rating_count", "rating"], ascending=[False, False], na_position="last")
        .drop_duplicates(subset=["product_id"], keep="first")
        .copy()
    )

    recs: list[dict[str, Any]] = []

    for _, row in unique_df.iterrows():
        rating = row.get("rating")
        rc = row.get("rating_count")
        disc = row.get("discount_percentage", 0) or 0
        price = row.get("discounted_price", 0) or 0
        peer = row.get("peer_median_price")
        sent = row.get("sentiment_label", "Neutral")
        cc = int(row.get("complaint_count", 0) or 0)
        themes = row.get("complaint_themes", "None")
        excerpt = _extract_review_excerpt(row.get("review_content", ""))

        rule = None
        priority = None
        reason = None
        action = None
        strength = None

        # Rule 1: Quality investigation (Low rating + complaints)
        if pd.notna(rating) and rating < 3.8 and cc >= 1:
            rule = "Quality Investigation Required"
            priority = "High"
            strength = "Strong" if (pd.notna(rc) and rc >= 100) else "Moderate"
            reason = (
                f"Low rating ({rating:.1f}/5.0) paired with {cc} detected complaint theme(s): {themes}."
            )
            action = (
                "Audit supplier quality, inspect returned units for the flagged complaint themes, "
                "and verify listing specifications match the shipped product."
            )
        # Rule 2: High discount + poor rating -> positioning issue
        elif pd.notna(rating) and disc >= 60 and rating < 3.9:
            rule = "Review Product Positioning"
            priority = "High"
            strength = "Strong" if (pd.notna(rc) and rc >= 100) else "Moderate"
            reason = (
                f"Deep discount ({disc:.0f}% off) has not yielded strong satisfaction (rating {rating:.1f}/5.0)."
            )
            action = (
                "Re-evaluate value proposition, clarify product limitations in description, "
                "and test reducing reliance on steep promotional discounting."
            )
        # Rule 3: Repeated complaints even with acceptable rating
        elif cc >= 2:
            rule = "Prioritize Complaint Investigation"
            priority = "Medium"
            strength = "Moderate"
            reason = (
                f"Multiple complaint themes detected ({themes}) despite a {rating:.1f}/5.0 rating."
                if pd.notna(rating)
                else f"Multiple complaint themes detected ({themes})."
            )
            action = (
                "Proactively address recurring friction points in product packaging, FAQ, or QA "
                "before negative sentiment erodes the overall rating."
            )
        # Rule 4: High-rated & high-engagement -> Promotion candidate
        elif pd.notna(rating) and rating >= 4.3 and pd.notna(rc) and rc >= 5000 and sent == "Positive" and cc == 0:
            rule = "Promotion Candidate"
            priority = "Opportunity"
            strength = "Strong"
            reason = (
                f"High rating ({rating:.1f}/5.0) backed by {int(rc):,} ratings, positive review sentiment, "
                "and zero detected complaint themes."
            )
            action = (
                "Consider featuring in seasonal promotions, cross-sell bundles, or sponsored placements "
                "(subject to inventory and margin checks)."
            )
        # Rule 5: High-rated with relatively high price vs similar peers
        elif pd.notna(rating) and rating >= 4.2 and pd.notna(peer) and peer > 0 and price > 1.5 * peer:
            rule = "Premium Price Benchmarking"
            priority = "Opportunity"
            strength = "Directional"
            reason = (
                f"Strong rating ({rating:.1f}/5.0) at ₹{price:,.0f}, which is "
                f"{((price - peer) / peer) * 100:.0f}% above similar category peers (median ₹{peer:,.0f})."
            )
            action = (
                "Highlight differentiators (warranty, build quality, brand trust) in listing copy "
                "to justify premium positioning against lower-priced peers."
            )

        if rule:
            recs.append(
                {
                    "product_id": row["product_id"],
                    "product_name": row["product_name"],
                    "main_category": row["main_category"],
                    "rating": round(float(rating), 2) if pd.notna(rating) else None,
                    "rating_count": int(rc) if pd.notna(rc) else None,
                    "discounted_price": round(float(price), 2),
                    "discount_percentage": round(float(disc), 1),
                    "sentiment_label": sent,
                    "complaint_themes": themes,
                    "rule_triggered": rule,
                    "priority": priority,
                    "evidence_strength": strength,
                    "reason": reason,
                    "suggested_action": action,
                    "supporting_review_excerpt": excerpt,
                }
            )

    recs_df = pd.DataFrame(recs)
    if not recs_df.empty:
        priority_order = {"High": 0, "Medium": 1, "Opportunity": 2}
        recs_df["_p_ord"] = recs_df["priority"].map(priority_order).fillna(3)
        recs_df = recs_df.sort_values(["_p_ord", "rating_count"], ascending=[True, False]).drop(columns=["_p_ord"])
    logger.info("Generated %d evidence-backed business recommendations.", len(recs_df))
    return recs_df


def compute_category_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute category-level metrics including sentiment and complaint rates."""
    grouped = (
        df.groupby("main_category", as_index=False)
        .agg(
            product_count=("product_id", "count"),
            unique_products=("product_id", "nunique"),
            avg_rating=("rating", "mean"),
            median_rating=("rating", "median"),
            avg_actual_price=("actual_price", "mean"),
            avg_discounted_price=("discounted_price", "mean"),
            median_discounted_price=("discounted_price", "median"),
            avg_discount_pct=("discount_percentage", "mean"),
            median_discount_pct=("discount_percentage", "median"),
            positive_pct=("sentiment_label", lambda s: (s == "Positive").mean() * 100),
            negative_pct=("sentiment_label", lambda s: (s == "Negative").mean() * 100),
            complaint_rate_pct=("has_complaint", lambda s: s.mean() * 100),
        )
        .sort_values("product_count", ascending=False)
    )
    for col in grouped.columns:
        if col not in {"main_category", "product_count", "unique_products"}:
            grouped[col] = grouped[col].round(2)
    return grouped
