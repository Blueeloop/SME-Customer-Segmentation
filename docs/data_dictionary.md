# Data Dictionary

## Input: `data/transactions.csv`

| Column | Type | Description |
|---|---|---|
| invoice_id | string | Invoice/order identifier |
| invoice_date | date | Transaction date |
| customer_id | string | SME customer identifier |
| product_category | string | Product category |
| quantity | int | Units purchased |
| unit_price | number | Unit price |
| line_amount | number | Line value (quantity * unit_price) |
| channel | string | Sales channel (Online/Sales Rep/Walk-in) |

## Output: `outputs/customer_segments.csv` (key columns)

| Column | Description |
|---|---|
| recency_days | Days since last purchase (snapshot - last invoice date) |
| frequency | Number of unique invoices/orders |
| monetary | Total spend |
| avg_order_value | Mean order value |
| cluster_kmeans | K-means cluster id |
| cluster_dbscan | DBSCAN cluster id (-1 = noise) |
| persona | Business-interpretable segment label |
