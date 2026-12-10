"""NLP sentiment analysis, TF-IDF keyword extraction, and product quality intelligence."""

from __future__ import annotations

import logging
import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

logger = logging.getLogger(__name__)

# Calibrated e-commerce sentiment lexicon (VADER-inspired)
POSITIVE_WORDS = {
    "good": 1.6, "great": 2.4, "excellent": 2.8, "amazing": 2.7, "awesome": 2.7,
    "best": 2.6, "love": 2.5, "loved": 2.4, "nice": 1.5, "perfect": 2.6,
    "super": 2.0, "superb": 2.5, "fantastic": 2.6, "wonderful": 2.5, "happy": 2.0,
    "satisfied": 2.0, "worth": 1.8, "value": 1.4, "reliable": 1.9, "durable": 2.0,
    "sturdy": 1.9, "fast": 1.5, "smooth": 1.6, "clean": 1.3, "easy": 1.4,
    "recommend": 2.1, "recommended": 2.1, "genuine": 1.8, "original": 1.5,
    "quality": 1.2, "works": 1.2, "working": 1.0, "fine": 1.1, "comfortable": 1.8,
    "impressive": 2.2, "brilliant": 2.4, "useful": 1.5, "helpful": 1.5,
    "affordable": 1.6, "budget": 1.0, "decent": 1.1, "solid": 1.6, "liked": 1.6,
}

NEGATIVE_WORDS = {
    "bad": -2.0, "worst": -3.0, "poor": -2.2, "terrible": -2.8, "horrible": -2.8,
    "awful": -2.7, "pathetic": -2.8, "useless": -2.6, "waste": -2.6, "wasted": -2.5,
    "broken": -2.4, "broke": -2.3, "damage": -2.1, "damaged": -2.2, "defective": -2.6,
    "defect": -2.4, "issue": -1.4, "issues": -1.5, "problem": -1.6, "problems": -1.7,
    "fail": -2.2, "failed": -2.3, "fails": -2.2, "slow": -1.5, "stopped": -1.8,
    "stop": -1.2, "cheap": -1.5, "flimsy": -2.0, "fragile": -1.7, "fake": -2.6,
    "duplicate": -2.0, "disappointed": -2.3, "disappointing": -2.3, "hate": -2.6,
    "heating": -1.5, "overheat": -2.1, "overheating": -2.2, "noise": -1.4, "noisy": -1.5,
    "leak": -1.9, "leaking": -2.0, "drain": -1.5, "draining": -1.6, "disconnect": -1.8,
    "disconnects": -1.9, "lag": -1.7, "lagging": -1.8, "hang": -1.6, "hangs": -1.7,
    "missing": -2.0, "return": -1.3, "returned": -1.5, "refund": -1.6, "dead": -2.4,
    "incompatible": -2.0, "loose": -1.4, "worst": -3.0, "unusable": -2.5,
}

NEGATIONS = {"not", "no", "never", "neither", "nor", "hardly", "barely", "dont", "don't", "didnt", "didn't", "doesnt", "doesn't", "isnt", "isn't", "wasnt", "wasn't", "wont", "won't", "cant", "can't"}
BOOSTERS = {"very": 1.35, "really": 1.3, "extremely": 1.5, "super": 1.35, "quite": 1.15, "too": 1.2, "highly": 1.35, "totally": 1.3}

COMPLAINT_THEMES: dict[str, list[str]] = {
    "Battery Problems": [
        r"\bbattery\s+(?:drain|issue|problem|backup|dies|dead|weak|bad|poor|low)\b",
        r"\b(?:drain|drains|draining)\s+(?:fast|quickly|battery)\b",
        r"\bpoor\s+battery\b",
    ],
    "Charging Problems": [
        r"\b(?:not|slow|stop|stopped)\s+charg(?:ing|e)\b",
        r"\bcharg(?:ing|er)\s+(?:issue|problem|slow|not\s+working|faulty|heat|heating)\b",
        r"\bloose\s+(?:port|pin|cable|connector)\b",
    ],
    "Durability & Build Quality": [
        r"\bstopped\s+working\b",
        r"\b(?:poor|bad|cheap|low|terrible)\s+(?:build|material|plastic|quality)\b",
        r"\b(?:broke|broken|flimsy|fragile|defective|damaged)\b",
        r"\bdead\s+(?:after|within|in)\b",
    ],
    "Connectivity & Compatibility": [
        r"\b(?:not\s+connecting|connectivity\s+issue|disconnects?|pairing\s+issue)\b",
        r"\b(?:not\s+compatible|compatibility\s+issue|incompatible)\b",
        r"\b(?:bluetooth|wifi|wi-fi)\s+(?:issue|problem|drop|drops)\b",
    ],
    "Performance & Heating": [
        r"\b(?:overheat(?:ing)?|heats?\s+up|too\s+hot)\b",
        r"\b(?:very\s+slow|lag(?:ging|s)?|hang(?:ing|s)?)\b",
        r"\b(?:noisy|loud\s+noise|water\s+leak(?:ing|age)?)\b",
    ],
    "Packaging & Missing Parts": [
        r"\b(?:missing\s+(?:part|item|cable|manual|accessory)|wrong\s+(?:item|product))\b",
        r"\b(?:damaged\s+(?:box|package|packaging)|used\s+product)\b",
    ],
}

COMPILED_COMPLAINTS = {
    theme: [re.compile(p, re.IGNORECASE) for p in patterns]
    for theme, patterns in COMPLAINT_THEMES.items()
}


def validate_review_alignment(df: pd.DataFrame) -> dict[str, Any]:
    """Validate alignment of bundled comma-separated review_id, review_title, and review_content."""
    rid_len = df["review_id"].fillna("").astype(str).str.split(",").str.len()
    rt_len = df["review_title"].fillna("").astype(str).str.split(",").str.len()
    rc_len = df["review_content"].fillna("").astype(str).str.split(",").str.len()

    exact_rid_rt = int((rid_len == rt_len).sum())
    exact_all_three = int(((rid_len == rt_len) & (rt_len == rc_len)).sum())
    total = len(df)

    return {
        "total_rows": total,
        "exact_rid_title_aligned": exact_rid_rt,
        "exact_all_three_aligned": exact_all_three,
        "misaligned_due_to_internal_commas": total - exact_all_three,
        "recommendation": (
            "Review text contains internal commas, so naive comma-splitting misaligns "
            "review_id with review_content. Perform NLP analysis at the product review-bundle level."
        ),
    }


def score_text_sentiment(text: str) -> dict[str, Any]:
    """Compute VADER-style lexicon sentiment scores with negation and booster handling."""
    if not text or not isinstance(text, str):
        return {"pos": 0.0, "neg": 0.0, "neu": 1.0, "compound": 0.0, "label": "Neutral"}

    tokens = re.findall(r"[a-zA-Z']+", text.lower())
    if not tokens:
        return {"pos": 0.0, "neg": 0.0, "neu": 1.0, "compound": 0.0, "label": "Neutral"}

    pos_sum = 0.0
    neg_sum = 0.0

    for i, tok in enumerate(tokens):
        valence = POSITIVE_WORDS.get(tok, NEGATIVE_WORDS.get(tok, 0.0))
        if valence == 0.0:
            continue

        # Check preceding 2 tokens for negation or intensifiers
        window = tokens[max(0, i - 2) : i]
        if any(w in NEGATIONS for w in window):
            valence *= -0.75
        for w in window:
            if w in BOOSTERS:
                valence *= BOOSTERS[w]

        if valence > 0:
            pos_sum += valence
        else:
            neg_sum += abs(valence)

    net = pos_sum - neg_sum
    # Normalize compound to [-1, 1] using VADER-style alpha=15
    compound = float(net / np.sqrt(net * net + 15.0)) if net != 0.0 else 0.0
    total_mag = pos_sum + neg_sum + 1e-9
    pos_ratio = round(pos_sum / total_mag, 3) if (pos_sum + neg_sum) > 0 else 0.0
    neg_ratio = round(neg_sum / total_mag, 3) if (pos_sum + neg_sum) > 0 else 0.0
    neu_ratio = round(max(0.0, 1.0 - pos_ratio - neg_ratio), 3)

    if compound >= 0.15:
        label = "Positive"
    elif compound <= -0.10:
        label = "Negative"
    else:
        label = "Neutral"

    return {
        "pos": pos_ratio,
        "neg": neg_ratio,
        "neu": neu_ratio,
        "compound": round(compound, 4),
        "label": label,
    }


def detect_complaint_themes(text: str) -> list[str]:
    """Identify recurring product complaint themes in review text."""
    if not text or not isinstance(text, str):
        return []
    matched = []
    for theme, patterns in COMPILED_COMPLAINTS.items():
        if any(p.search(text) for p in patterns):
            matched.append(theme)
    return matched


def extract_tfidf_keywords(
    texts: pd.Series,
    top_n: int = 15,
    ngram_range: tuple[int, int] = (1, 2),
) -> list[dict[str, Any]]:
    """Extract top TF-IDF keywords/phrases from a series of review texts."""
    clean_texts = texts.dropna().astype(str)
    clean_texts = clean_texts[clean_texts.str.strip().ne("")]
    if len(clean_texts) < 3:
        return []

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=ngram_range,
        max_features=1000,
        min_df=2,
        token_pattern=r"(?u)\b[a-zA-Z]{3,}\b",
    )
    try:
        matrix = vectorizer.fit_transform(clean_texts)
    except ValueError:
        return []

    scores = np.asarray(matrix.mean(axis=0)).ravel()
    terms = vectorizer.get_feature_names_out()
    top_idx = scores.argsort()[::-1][:top_n]
    return [
        {"keyword": str(terms[i]), "tfidf_score": round(float(scores[i]), 4)}
        for i in top_idx
    ]


def extract_contrastive_negative_keywords(
    neg_texts: pd.Series,
    pos_texts: pd.Series,
    top_n: int = 15,
) -> list[dict[str, Any]]:
    """Extract keywords/phrases disproportionately frequent in negative/complaint reviews."""
    neg_clean = neg_texts.dropna().astype(str)
    pos_clean = pos_texts.dropna().astype(str)
    if len(neg_clean) < 3 or len(pos_clean) < 3:
        return extract_tfidf_keywords(neg_clean, top_n=top_n)

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=1200,
        min_df=2,
        token_pattern=r"(?u)\b[a-zA-Z]{3,}\b",
    )
    all_texts = pd.concat([neg_clean, pos_clean], ignore_index=True)
    try:
        mat = vectorizer.fit_transform(all_texts)
    except ValueError:
        return []

    n_neg = len(neg_clean)
    neg_mean = np.asarray(mat[:n_neg].mean(axis=0)).ravel()
    pos_mean = np.asarray(mat[n_neg:].mean(axis=0)).ravel()
    diff = neg_mean - pos_mean
    terms = vectorizer.get_feature_names_out()
    top_idx = diff.argsort()[::-1][:top_n]
    return [
        {"keyword": str(terms[i]), "tfidf_score": round(float(diff[i]), 4)}
        for i in top_idx
        if diff[i] > 0
    ]


def enrich_with_nlp(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run sentiment scoring, complaint detection, and TF-IDF keyword extraction."""
    out = df.copy()
    alignment_report = validate_review_alignment(out)

    combined_text = (
        out["review_title"].fillna("").astype(str)
        + " . "
        + out["review_content"].fillna("").astype(str)
    )

    sent_results = combined_text.apply(score_text_sentiment)
    out["sentiment_pos"] = sent_results.apply(lambda d: d["pos"])
    out["sentiment_neg"] = sent_results.apply(lambda d: d["neg"])
    out["sentiment_neu"] = sent_results.apply(lambda d: d["neu"])
    out["sentiment_compound"] = sent_results.apply(lambda d: d["compound"])
    out["sentiment_label"] = sent_results.apply(lambda d: d["label"])

    # Complaint theme detection
    themes_series = combined_text.apply(detect_complaint_themes)
    out["complaint_themes"] = themes_series.apply(lambda lst: ", ".join(lst) if lst else "None")
    out["complaint_count"] = themes_series.apply(len)
    out["has_complaint"] = out["complaint_count"] > 0

    # Investigation priority
    def _priority(row: pd.Series) -> str:
        rating = row.get("rating")
        cc = row.get("complaint_count", 0)
        sent = row.get("sentiment_label", "Neutral")
        if (pd.notna(rating) and rating < 3.8 and cc >= 1) or (sent == "Negative" and cc >= 2):
            return "High"
        if cc >= 1 or (pd.notna(rating) and rating < 3.8) or sent == "Negative":
            return "Medium"
        return "Low"

    out["investigation_priority"] = out.apply(_priority, axis=1)

    # Extract TF-IDF keywords for positive and negative/complaint review bundles
    clean_pos_texts = combined_text[(out["sentiment_label"] == "Positive") & (out["complaint_count"] == 0)]
    neg_texts = combined_text[(out["sentiment_label"] == "Negative") | (out["complaint_count"] > 0)]

    nlp_summary = {
        "alignment_report": alignment_report,
        "sentiment_counts": out["sentiment_label"].value_counts().to_dict(),
        "positive_keywords": extract_tfidf_keywords(clean_pos_texts, top_n=15),
        "negative_keywords": extract_contrastive_negative_keywords(neg_texts, clean_pos_texts, top_n=15),
    }
    logger.info("NLP enrichment complete. Sentiment distribution: %s", nlp_summary["sentiment_counts"])
    return out, nlp_summary
