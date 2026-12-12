# SME Customer Segmentation

This project segments SME customers using transaction-level purchase behavior (RFM) to identify which groups to prioritize for retention and growth.

## What This Project Does

- Builds RFM features from transaction data (recency, frequency, monetary value, average order value)
- Compares clustering approaches (K-means model selection by silhouette + DBSCAN density comparison)
- Produces business-interpretable personas and campaign recommendations
- Exports segment assignments, profile tables, and visuals

## Key Results (synthetic demo dataset)

- 420 customers (snapshot 2025-12-31), 17,866 transaction lines / 6,021 invoices
- Selected K-means: **k=6**, silhouette **0.499**
- DBSCAN comparison (eps=0.8, min_samples=8): 2 clusters, 6.4% noise, silhouette 0.249 (lower coverage/interpretability for this use case)

| Segment | Customers | Revenue share | Median R / F / M | Recommended action |
|---|---:|---:|---:|---|
| Champions (retain & upsell) | 65 (15.5%) | 56.6% | 30d / 39 / ₦7.29M | Priority retention, loyalty, cross-sell |
| Loyal Regulars (grow basket) | 120 (28.6%) | 19.7% | 64d / 16.5 / ₦1.47M | Bundles, thresholds, reorder nudges |
| High-Value At Risk (win back) | 73 (17.4%) | 18.1% | 120d / 7 / ₦2.05M | Personal win-back, time-bound offer |
| Dormant Low Value (low-cost nurture) | 88 (21.0%) | 3.7% | 366d / 5 / ₦231k | Low-cost automated nurture only |
| Hibernating Low-Spend (nurture) | 74 (17.6%) | 1.9% | 131d / 5 / ₦206k | Light reactivation, monitor return |

See `outputs/metrics_summary.json` and `outputs/persona_cards.csv`.

## Data Source / Reproducibility

- **Demo run uses synthetic SME transaction data** (`data/transactions.csv`, seed `20261204`) to keep the project fully reproducible.
- To use real data, replace `data/transactions.csv` with a transaction export using the same schema (see `docs/data_dictionary.md`) and rerun the pipeline.

## Project Structure

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── data/
│   └── transactions.csv
├── docs/
│   ├── data_dictionary.md
│   └── methodology.md
├── figures/
│   ├── k_selection.png
│   ├── segment_scatter.png
│   ├── segment_profile_heatmap.png
│   └── revenue_share.png
├── outputs/
│   ├── customer_segments.csv
│   ├── evaluation_summary.md
│   ├── k_selection.csv
│   ├── metrics_summary.json
│   ├── persona_cards.csv
│   └── segment_profiles.csv
├── reports/
│   └── campaign_recommendations.md
└── src/
    ├── generate_data.py
    └── segment_customers.py
```

## How to Run

```bash
py -3 -m pip install -r requirements.txt
py -3 src/generate_data.py      # optional: regenerate synthetic demo data
py -3 src/segment_customers.py  # build RFM, cluster, and export outputs
```

## Limitations

- Segments are based on transaction behavior only (no margin, support, or channel-cost data).
- K-means assumes roughly spherical clusters after scaling; DBSCAN is sensitive to density/eps choice.
- Persona names are rule-based interpretations of cluster profiles and should be validated with business context.

## Author

**Ajayi Ayomide Samuel**
