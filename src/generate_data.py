from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "transactions.csv"
SEED = 20261204


def main() -> None:
    rng = np.random.default_rng(SEED)
    n_customers = 420
    start = pd.Timestamp("2024-01-01")
    end = pd.Timestamp("2025-12-31")
    days = (end - start).days

    # latent segments to create realistic structure (not used as labels in outputs)
    # 0: high-value regulars, 1: growing mid, 2: occasional bulk, 3: at-risk/churned, 4: new/light
    probs = np.array([0.12, 0.28, 0.15, 0.25, 0.20])
    seg = rng.choice(len(probs), size=n_customers, p=probs)

    rows = []
    invoice = 100000
    for cid in range(1, n_customers + 1):
        s = seg[cid - 1]
        if s == 0:
            freq = rng.poisson(28) + 12
            monetary_mu, monetary_sigma = 180_000, 60_000
            recency_bias = 20
        elif s == 1:
            freq = rng.poisson(12) + 5
            monetary_mu, monetary_sigma = 85_000, 30_000
            recency_bias = 35
        elif s == 2:
            freq = rng.poisson(5) + 2
            monetary_mu, monetary_sigma = 260_000, 120_000
            recency_bias = 60
        elif s == 3:
            freq = rng.poisson(6) + 2
            monetary_mu, monetary_sigma = 55_000, 25_000
            recency_bias = 220
        else:
            freq = rng.poisson(3) + 1
            monetary_mu, monetary_sigma = 35_000, 15_000
            recency_bias = 80

        freq = max(1, int(freq))
        # choose a customer-specific recency anchor
        last_days_ago = int(np.clip(rng.gamma(2.0, recency_bias / 2), 1, days - 10))
        last_date = end - pd.Timedelta(days=last_days_ago)
        # spread orders before last_date
        for _ in range(freq):
            if last_date <= start + pd.Timedelta(days=10):
                order_date = start + pd.Timedelta(days=int(rng.integers(0, 10)))
            else:
                order_date = start + pd.Timedelta(days=int(rng.integers(0, (last_date - start).days + 1)))
            n_lines = int(rng.integers(1, 6))
            for _l in range(n_lines):
                qty = int(np.clip(rng.poisson(6) + 1, 1, 60))
                unit_price = max(500, rng.normal(monetary_mu / 20, monetary_sigma / 40))
                amount = round(qty * unit_price, 2)
                category = rng.choice(["Office Supplies", "Packaging", "Electronics", "Cleaning", "Beverages", "Stationery"], p=[0.2,0.18,0.12,0.15,0.2,0.15])
                rows.append({
                    "invoice_id": f"INV-{invoice}",
                    "invoice_date": order_date.date().isoformat(),
                    "customer_id": f"SME-{cid:04d}",
                    "product_category": category,
                    "quantity": qty,
                    "unit_price": round(unit_price, 2),
                    "line_amount": amount,
                    "channel": rng.choice(["Online", "Sales Rep", "Walk-in"], p=[0.45,0.35,0.20]),
                })
            invoice += 1

    df = pd.DataFrame(rows)
    # inject a few outliers (very large bulk purchases)
    outlier_customers = rng.choice(df["customer_id"].unique(), size=8, replace=False)
    extra = []
    for c in outlier_customers:
        for k in range(2):
            extra.append({
                "invoice_id": f"INV-{invoice}",
                "invoice_date": (end - pd.Timedelta(days=int(rng.integers(5, 120)))).date().isoformat(),
                "customer_id": c,
                "product_category": "Electronics",
                "quantity": int(rng.integers(50, 120)),
                "unit_price": round(float(rng.uniform(15000, 35000)), 2),
                "line_amount": 0.0,
                "channel": "Sales Rep",
            })
            extra[-1]["line_amount"] = round(extra[-1]["quantity"] * extra[-1]["unit_price"], 2)
            invoice += 1
    df = pd.concat([df, pd.DataFrame(extra)], ignore_index=True)
    df = df.sort_values(["invoice_date", "invoice_id"]).reset_index(drop=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"wrote {OUT} rows={len(df)} customers={df['customer_id'].nunique()} invoices={df['invoice_id'].nunique()}")
    print(df["invoice_date"].min(), df["invoice_date"].max())


if __name__ == "__main__":
    main()
