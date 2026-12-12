# SME Customer Segmentation

Segment SME customers from transaction behavior (RFM) to identify which groups to prioritize for retention and growth.

## Business Question

Which SME customer segments should the business prioritize for retention and growth?

## Key Results

- **Customers analyzed:** 420 (snapshot 2025-12-31) from 6,021 invoices / 17,866 transaction lines
- **Selected model:** K-means, **k=6** (silhouette 0.499; best among k=3–7)
- **Comparison model:** DBSCAN (eps=0.8, min_samples=8) found 2 clusters with 6.4% noise (silhouette 0.249 on non-noise points) — useful as a density check, but lower coverage/interpretability for campaign use

| Segment | Customers | Revenue share | Median recency | Median frequency | Median monetary | Action |
|---|---:|---:|---:|---:|---:|---|
| Champions (retain & upsell) | 65 (15.5%) | 56.6% | 30d | 39 | ₦7.29M | Priority retention, loyalty, cross-sell |
| Loyal Regulars (grow basket) | 120 (28.6%) | 19.7% | 64d | 16.5 | ₦1.47M | Bundles, thresholds, reorder nudges |
| High-Value At Risk (win back) | 73 (17.4%) | 18.1% | 120d | 7 | ₦2.05M | Personal win-back, time-bound offer |
| Dormant Low Value (low-cost nurture) | 88 (21.0%) | 3.7% | 358d | 7 | ₦360k | Low-cost automated nurture only |
| Hibernating Low-Spend (nurture) | 74 (17.6%) | 1.9% | 131d | 5 | ₦206k | Light reactivation, monitor return |

**Interpretation:** Champions are the core revenue concentration (15.5% of customers, 56.6% of revenue). The highest-impact growth/retention plays are protecting Champions and recovering High-Value At-Risk customers before they lapse further.

## Visuals

### Segment map (Recency vs Monetary; bubble = frequency)
![Segment scatter](figures/segment_scatter.png)

### Revenue concentration by segment
![Revenue share](figures/revenue_share.png)

### Segment profile (normalized medians)
![Segment profile heatmap](figures/segment_profile_heatmap.png)

### K selection (silhouette / inertia)
![K selection](figures/k_selection.png)

## Method

1. **RFM features** (per customer, snapshot = max invoice date + 1 day)
   - Recency: days since last purchase
   - Frequency: unique invoice count
   - Monetary: total spend
   - Avg order value: supporting profile feature
2. **Preparation**: retained outliers (realistic bulk buyers); applied `log1p` to skewed features (`frequency`, `monetary`, `avg_order_value`); standardized with `StandardScaler`.
3. **K-means selection**: evaluated k=2–7; chose k=6 by silhouette (with k>=3 interpretability constraint).
4. **DBSCAN comparison**: swept eps values; best density result (eps=0.8, min_samples=8) yielded 2 clusters + 6.4% noise. K-means was kept for final personas due to full customer coverage and clearer business segments.
5. **Persona labeling**: rule-based labels applied to cluster medians (R/F/M/AOV) for business interpretability; campaign actions mapped per persona.

Full details: `docs/methodology.md`.

## Data Source / Reproducibility

- **Demo run uses synthetic SME transaction data** (`data/transactions.csv`, seed `20261204`) for full reproducibility.
- The schema is designed to match a real transaction export. To use real data, replace `data/transactions.csv` with the same columns and rerun:

```bash
py -3 -m pip install -r requirements.txt
py -3 src/segment_customers.py
```

Optional (regenerate synthetic demo data): `py -3 src/generate_data.py`

Input schema: `docs/data_dictionary.md`.

## Project Structure

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── data/
│   └── transactions.csv                # input transactions (synthetic demo)
├── src/
│   ├── generate_data.py                # synthetic data generator
│   └── segment_customers.py            # RFM + clustering + personas + exports
├── outputs/
│   ├── customer_segments.csv           # per-customer features + cluster/persona
│   ├── segment_profiles.csv            # segment medians/shares
│   ├── persona_cards.csv               # persona + recommended action
│   ├── k_selection.csv                 # k vs silhouette/inertia
│   ├── metrics_summary.json            # run metrics/config
│   └── evaluation_summary.md           # compact summary
├── figures/
│   ├── k_selection.png
│   ├── segment_scatter.png
│   ├── segment_profile_heatmap.png
│   └── revenue_share.png
├── reports/
│   └── campaign_recommendations.md
└── docs/
    ├── data_dictionary.md
    └── methodology.md
```

## Limitations & Next Steps

- Transaction behavior only (no margin, returns, support tickets, or acquisition channel cost).
- K-means assumes compact clusters after scaling; DBSCAN is sensitive to density/eps and produced coarse clusters here.
- Persona rules are transparent but should be validated with domain stakeholders.
- Next steps: add customer-lifetime-value/margin features, stability checks across time windows, and campaign lift measurement (A/B or holdout).

## Author

**Ajayi Ayomide Samuel**
