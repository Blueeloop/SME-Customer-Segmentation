# Methodology

## Features (RFM)
- **Recency**: days since last purchase relative to a snapshot date (max invoice date + 1 day).
- **Frequency**: count of unique invoices.
- **Monetary**: total line amount.
- **Avg order value**: mean order value (supporting feature for interpretability).

## Preparation
- Retain outliers (realistic large bulk buyers) but apply `log1p` to skewed features (`frequency`, `monetary`, `avg_order_value`).
- Standardize features with `StandardScaler` before distance-based clustering.

## Clustering
- **K-means**: evaluated k=2..7; selected k by silhouette score with business-interpretability constraint (k>=3 considered).
- **DBSCAN**: density-based comparison across eps values; reported cluster count, noise rate, and silhouette (excluding noise).

## Segmentation & actions
- Final personas are rule-based labels applied to K-means cluster profiles (median R/F/M/AOV) to keep segments business-interpretable.
- Campaign recommendations prioritize retention/growth impact (high-value and at-risk segments first).
