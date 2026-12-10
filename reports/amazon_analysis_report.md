# Amazon Product Data Analysis Report

## 1. Executive Summary

An end-to-end exploratory data analysis (EDA) and data quality engineering audit was conducted on the Kaggle Amazon Sales Dataset (`amazon.csv`). Starting from **1,465 raw rows** across **16 columns**, we resolved **104 confirmed redundant `(product_id, review_id)` cross-category scrape duplicates** to produce a validated dataset of **1,361 product-review listings** representing **1,351 unique products** across **9 main categories** (all priced in Indian Rupees, `INR ₹`).

Key findings:
- **Catalog Concentration:** Three main categories—`Electronics` (496 listings), `Home & Kitchen` (448), and `Computers & Accessories` (379)—account for **97.2%** of the dataset.
- **Pricing & Discounts:** Prices are strongly right-skewed (`actual_price` mean ₹5,678.13 vs. median ₹1,795.00; `discounted_price` mean ₹3,289.12 vs. median ₹899.00). Discounts average **46.86%** (median **49.0%**), with `Computers & Accessories` averaging **53.45%** off.
- **Ratings & Engagement:** Customer ratings are tightly clustered and left-skewed around a mean of **4.09** (median **4.10**, IQR **0.40**). `rating_count` is heavily right-skewed (mean **17,793** vs. median **4,859**, max **426,973**).
- **Discount–Rating Relationship:** Spearman rank correlation between `discount_percentage` and `rating` is weakly negative (*r* = **-0.151**), indicating deeper discounts do not guarantee higher customer ratings.

---

## 2. Dataset Overview

- **Source:** Kaggle Amazon Sales Dataset (`data/raw/amazon.csv`)
- **Raw Dimensions:** `1,465` rows × `16` columns (`4.74 MB` on disk)
- **Cleaned Dimensions:** `1,361` rows × `43` columns (original + derived + scaled features) in `data/processed/amazon_cleaned.csv`
- **Monetary Unit:** Indian Rupee (`INR`, symbol `₹`) across 100% of records.

---

## 3. Data Quality Findings

| Metric | Before Cleaning | After Cleaning |
|---|---:|---:|
| Row count | 1,465 | 1,361 |
| Unique `product_id` | 1,351 | 1,351 |
| Exact duplicate rows | 0 | 0 |
| Duplicate `(product_id, review_id)` pairs | 104 | 0 |
| Missing/malformed `rating` | 1 (`\|` on `B08L12N5H1`) | 1 (`NaN`, flagged) |
| Missing `rating_count` | 2 (`B0B94JPY2N`, `B0BQRJ3C47`) | 2 (`<NA>`, flagged) |

- **No fabrication or zero-imputation:** Missing `rating` and `rating_count` values were preserved as `NaN`/`<NA>` with explicit boolean indicator columns (`has_rating`, `has_rating_count`, `has_review`) rather than replacing them with `0` or the mean.
- **Granularity insight:** Exact row duplicates were `0` because `product_link` and `category` vary when the same product is scraped from multiple category pages. Each row's `review_id` column stores a comma-separated bundle of customer review IDs. Removing only confirmed `(product_id, review_id)` duplicates eliminated 104 redundant rows without losing any unique `product_id` (1,351 retained).

---

## 4. Cleaning Methodology

1. **Deduplication:** Dropped 104 redundant `(product_id, review_id)` rows (`keep="first"`).
2. **Currency & Price Parsing:** Extracted currency symbol (`₹` → `INR`) into `currency_symbol` and `currency`, stripped formatting, and converted `actual_price` and `discounted_price` to `float64`.
3. **Discount & Rating Validation:** Converted `discount_percentage` to `float64` (validated in `[0, 100]`), coerced malformed `rating` (`|`) to `NaN` (validated in `[0, 5]`), and parsed `rating_count` to nullable `Int64` (validated `>= 0`).
4. **Text Normalization:** Trimmed leading/trailing whitespace and collapsed repeated spaces on textual columns while preserving original meaning and punctuation.
5. **Automated Assertions:** Verified all dtypes, non-negativity, range constraints, and duplicate counts via `validate_cleaned_data()`.

---

## 5. Transformation and Standardization

- **Data Standardization:** Standardized all column names to `snake_case`, parsed pipe-delimited `category` into `main_category`, `sub_category`, and `category_depth` (2 to 7 levels), and standardized `&` spacing in category labels.
- **Derived Features:** `discount_amount`, `price_difference`, `calculated_discount_percentage`, `discount_discrepancy_pct` (0 rows exceeded 1 percentage point), `is_price_consistent`, `review_text_length`, `product_name_length`, and `review_count_in_row`.
- **Statistical Scaling:** Demonstrated `StandardScaler` (`*_zscore`) and `MinMaxScaler` (`*_minmax`) on numerical features while keeping original INR prices, percentages, ratings, and counts untouched. Scaling is **not required** for descriptive EDA because interpretable business units (`₹`, `%`, stars) are essential for stakeholder communication.

---

## 6. Exploratory Data Analysis (EDA) Findings

### Statistical Summary (`outputs/analysis_summary.csv`)

| Feature | Count | Mean | Median | Std Dev | IQR | Skewness |
|---|---:|---:|---:|---:|---:|---:|
| `actual_price` (₹) | 1,361 | 5,678.13 | 1,795.00 | 11,181.38 | 3,701.00 | 4.45 |
| `discounted_price` (₹) | 1,361 | 3,289.12 | 899.00 | 7,150.33 | 1,820.00 | 4.32 |
| `discount_percentage` (%) | 1,361 | 46.86 | 49.00 | 21.67 | 32.00 | -0.24 |
| `discount_amount` (₹) | 1,361 | 2,389.01 | 802.00 | 4,723.16 | 1,620.00 | 4.95 |
| `rating` (0–5) | 1,360 | 4.09 | 4.10 | 0.30 | 0.40 | -1.23 |
| `rating_count` | 1,359 | 17,793.05 | 4,859.00 | 42,148.49 | 15,308.50 | 5.65 |

### Outlier Analysis (1.5 × IQR)
- `discounted_price`: 209 upper-tail outliers (15.36%, ₹4,995–₹77,990) — valid premium TVs/appliances.
- `actual_price`: 185 upper-tail outliers (13.59%, ₹10,295–₹139,900) — valid high-MRP electronics.
- `rating_count`: 130 upper-tail outliers (9.57%, 39,724–426,973) — valid mass-market bestsellers.
- `rating`: 19 outliers (1.40%, 2.0–5.0) — valid low-rating tail.
- **Decision:** Retained all IQR outliers as genuine market characteristics rather than data errors.

---

## 7. Product and Pricing Insights

- `Electronics` carries the highest average MRP (`₹10,364.61`) and selling price (`₹6,172.64`), while `OfficeProducts` has the lowest average selling price (`₹301.58`) and lowest average discount (`12.35%`) alongside the highest average rating (`4.31`).
- `Computers & Accessories` uses aggressive discounting (`53.45%` mean, `56.0%` median) on lower-ticket accessories (mean selling price `₹939.46`).
- Spearman correlation between `discounted_price` and `discount_percentage` is `-0.366`: higher-priced items tend to have smaller percentage discounts, even though their absolute rupee discount (`discount_amount`) is large (`r = 0.717` with `discounted_price`).

---

## 8. Ratings and Review Insights

- **CSV Review Rows vs. `rating_count`:** Each row in `amazon.csv` represents a product listing with an aggregated sample of up to 8 review snippets (`review_count_in_row`), whereas `rating_count` reflects total historical customer ratings on Amazon. These two metrics must not be conflated.
- `review_text_length` correlates positively with `discounted_price` (`r = 0.368`) and `actual_price` (`r = 0.360`), showing buyers write more detailed reviews for higher-ticket purchases.
- Correlation does not imply causation: higher `rating_count` correlates modestly with `rating` (`r = 0.190`), likely reflecting popularity/survivorship bias where well-liked products accumulate more orders and reviews over time.

---

## 9. Limitations

1. **Cross-sectional scrape:** No timestamps for price history or review dates; seasonality and price elasticity cannot be measured.
2. **Category imbalance:** 97.2% of listings fall into 3 categories; smaller categories (`Toys & Games`, `Car & Motorbike`, `Health & PersonalCare`) have only 1 listing each.
3. **Sampled reviews:** `review_content` contains concatenated review excerpts per row rather than individual review-level timestamps or verified-purchase flags.

---

## 10. Actionable Recommendations

1. **Optimize Discount Tiers in `Electronics` & `Home & Kitchen`:** Since deep discounts (`>60%`) show a slight negative correlation with ratings (`r = -0.151`), avoid excessive markdowns on low-rated SKUs and focus promotions on 4.2+ rated products.
2. **Leverage Detailed Reviews on High-Ticket Items:** Highlight top-voted long-form reviews on `Electronics` and `Home & Kitchen` listings where buyers rely heavily on peer feedback before spending `>₹5,000`.
3. **Audit Low-Rated Outliers (`<3.5`):** Prioritize root-cause analysis on the 19 rating outliers to address quality or description-mismatch issues.

---

## 11. Conclusion

The pipeline successfully transformed `amazon.csv` into a validated, analysis-ready dataset (`amazon_cleaned.csv`) supported by 12 reproducible visualizations, an executable Jupyter Notebook (`notebooks/amazon_eda.ipynb`), and an interactive local dashboard.
