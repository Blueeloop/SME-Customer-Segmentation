from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'transactions.csv'
OUT = ROOT / 'outputs'
FIG = ROOT / 'figures'
SEED = 20261204


def load_rfm():
    tx = pd.read_csv(DATA, parse_dates=['invoice_date'])
    snapshot = tx['invoice_date'].max() + pd.Timedelta(days=1)
    orders = tx.groupby(['customer_id', 'invoice_id', 'invoice_date'], as_index=False).agg(
        order_value=('line_amount', 'sum'),
    )
    rfm = orders.groupby('customer_id').agg(
        recency_days=('invoice_date', lambda s: (snapshot - s.max()).days),
        frequency=('invoice_id', 'nunique'),
        monetary=('order_value', 'sum'),
        avg_order_value=('order_value', 'mean'),
        first_purchase=('invoice_date', 'min'),
        last_purchase=('invoice_date', 'max'),
    ).reset_index()
    rfm['tenure_days'] = (rfm['last_purchase'] - rfm['first_purchase']).dt.days.clip(lower=1)
    return rfm, snapshot, tx


def choose_k(X):
    rows = []
    for k in range(2, 8):
        km = KMeans(n_clusters=k, n_init=20, random_state=SEED)
        labels = km.fit_predict(X)
        sil = silhouette_score(X, labels)
        rows.append({'k': k, 'inertia': float(km.inertia_), 'silhouette': float(sil)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'k_selection.csv', index=False)
    cand = df[df['k'] >= 3]
    best_k = int(cand.sort_values(['silhouette', 'k'], ascending=[False, True]).iloc[0]['k'])
    return {'best_k': best_k, 'table': rows}


def run_kmeans(rfm, X, k):
    km = KMeans(n_clusters=k, n_init=30, random_state=SEED)
    rfm = rfm.copy()
    rfm['cluster_kmeans'] = km.fit_predict(X)
    return rfm


def run_dbscan(rfm, X):
    best = None
    for eps in [0.6, 0.8, 1.0, 1.2, 1.5]:
        db = DBSCAN(eps=eps, min_samples=8)
        labels = db.fit_predict(X)
        n_clusters = len(set(labels) - {-1})
        noise = float(np.mean(labels == -1))
        if n_clusters < 2:
            continue
        mask = labels != -1
        sil = float(silhouette_score(X[mask], labels[mask])) if mask.sum() > 50 and len(set(labels[mask])) > 1 else np.nan
        score = (n_clusters >= 2, -noise, sil if not np.isnan(sil) else -1)
        if best is None or score > best['score']:
            best = {'eps': eps, 'min_samples': 8, 'n_clusters': n_clusters, 'noise_rate': noise, 'silhouette_ex_noise': None if np.isnan(sil) else sil, 'labels': labels, 'score': score}
    rfm = rfm.copy()
    if best is None:
        rfm['cluster_dbscan'] = -1
        best = {'eps': None, 'min_samples': 8, 'n_clusters': 0, 'noise_rate': 1.0, 'silhouette_ex_noise': None}
    else:
        rfm['cluster_dbscan'] = best['labels']
    return rfm, best


def name_segments(prof):
    df = prof.copy()
    r_q = df['recency_days'].median()
    f_q = df['frequency'].median()
    m_q = df['monetary'].median()
    names = {}
    for _, row in df.iterrows():
        seg = int(row['segment_name'])
        r, f, m = row['recency_days'], row['frequency'], row['monetary']
        if r <= r_q and f >= f_q and m >= m_q:
            names[seg] = 'Champions (retain & upsell)'
        elif r > r_q and m >= m_q:
            names[seg] = 'High-Value At Risk (win back)'
        elif r <= r_q and f >= f_q:
            names[seg] = 'Loyal Regulars (grow basket)'
        elif r <= r_q and f < f_q:
            names[seg] = 'New / Light Buyers (activate)'
        elif r > 250 and m < m_q:
            names[seg] = 'Dormant Low Value (low-cost nurture)'
        elif r > r_q and m < m_q:
            names[seg] = 'Hibernating Low-Spend (nurture)'
        else:
            names[seg] = 'Needs Review'
    # disambiguate duplicates with clear qualifiers
    used = {}
    final = {}
    for _, row in df.sort_values(['monetary','frequency'], ascending=False).iterrows():
        k = int(row['segment_name']); v = names[k]
        used[v] = used.get(v, 0) + 1
        if used[v] == 1:
            final[k] = v
        else:
            r, f, m = row['recency_days'], row['frequency'], row['monetary']
            if v == 'Hibernating Low-Spend (nurture)':
                final[k] = 'Hibernating Recent Low-Spend (nurture)' if r < 200 else 'Dormant Low Value (low-cost nurture)'
            elif v == 'Dormant Low Value (low-cost nurture)':
                final[k] = 'Deep Dormant (suppress / minimal touch)'
            else:
                final[k] = f"{v} - tier {used[v]}"
    # final uniqueness guard
    seen={}
    for k,v in list(final.items()):
        seen[v]=seen.get(v,0)+1
        if seen[v]>1:
            final[k]=v.replace(' (', f' {seen[v]} (',1) if '(' in v else f"{v} {seen[v]}"
    return final


def persona_cards(prof):
    actions = {
        'Champions (retain & upsell)': 'Priority retention: dedicated account manager, loyalty perks, early access, cross-sell higher-margin bundles.',
        'Loyal Regulars (grow basket)': 'Grow value: bundle offers, volume thresholds, reorder reminders, category expansion.',
        'High-Value At Risk (win back)': 'Urgent win-back: personal outreach, time-bound incentive, diagnose service/price issues.',
        'Lapsed Bulk Buyers (reactivate)': 'Reactivate around projects: bulk/seasonal quotes, replenishment reminders, sales-rep check-in.',
        'New / Light Buyers (activate)': 'Onboard/activate: welcome offers, range education, free-delivery threshold, second-purchase nudge.',
        'Hibernating Low-Spend (nurture)': 'Low-cost automated reactivation: replenishment reminder, small basket incentive, monitor for return.',
        'Dormant Low Value (low-cost nurture)': 'Low-cost automated nurture only; avoid heavy discounts, prioritize list hygiene.',
    }
    cards = []
    for _, r in prof.iterrows():
        name = r['persona']
        base = name
        # handle suffixed duplicate names
        for k in actions:
            if name.startswith(k):
                base = k
                break
        action = actions.get(name, actions.get(base, 'Review manually and align with account team.'))
        cards.append({
            'persona': name,
            'customers': int(r['customers']),
            'customer_share_pct': round(float(r['customer_share']) * 100, 2),
            'revenue_share_pct': round(float(r['revenue_share']) * 100, 2),
            'median_recency_days': float(r['recency_days']),
            'median_frequency': float(r['frequency']),
            'median_monetary': round(float(r['monetary']), 2),
            'median_avg_order_value': round(float(r['avg_order_value']), 2),
            'recommended_action': action,
        })
    return cards


def make_figures(rfm, prof, k_table):
    FIG.mkdir(parents=True, exist_ok=True)
    ks = pd.DataFrame(k_table)
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(ks['k'], ks['silhouette'], marker='o', color='#1f6f78')
    ax1.set_xlabel('k')
    ax1.set_ylabel('Silhouette score')
    ax2 = ax1.twinx()
    ax2.plot(ks['k'], ks['inertia'], marker='s', color='#b7791f', alpha=0.6)
    ax2.set_ylabel('Inertia')
    ax1.set_title('K-means model selection')
    fig.tight_layout()
    fig.savefig(FIG / 'k_selection.png', dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.8, 5))
    for name, g in rfm.groupby('persona'):
        ax.scatter(g['recency_days'], g['monetary'], s=np.clip(g['frequency'] * 2, 10, 120), alpha=0.55, label=name)
    ax.set_xlabel('Recency (days since last purchase)')
    ax.set_ylabel('Monetary (total value)')
    ax.set_title('SME customer segments (RFM)')
    ax.legend(frameon=False, fontsize=7, bbox_to_anchor=(1.02, 1), loc='upper left')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / 'segment_scatter.png', dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    p = prof.sort_values('revenue_share', ascending=True)
    ax.barh(p['persona'], p['revenue_share'] * 100, color='#1f6f78')
    ax.set_xlabel('Revenue share (%)')
    ax.set_title('Revenue share by segment')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / 'revenue_share.png', dpi=160)
    plt.close(fig)

    cols = ['recency_days', 'frequency', 'monetary', 'avg_order_value']
    z = prof.set_index('persona')[cols].copy()
    z = (z - z.min()) / (z.max() - z.min()).replace(0, 1)
    fig, ax = plt.subplots(figsize=(8.5, 0.55 * len(z) + 1.5))
    im = ax.imshow(z.values, aspect='auto', cmap='YlGnBu')
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(['Recency', 'Frequency', 'Monetary', 'Avg order'])
    ax.set_yticks(range(len(z.index)))
    ax.set_yticklabels(z.index)
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            ax.text(j, i, f"{z.values[i, j]:.2f}", ha='center', va='center', fontsize=8)
    ax.set_title('Segment profile (normalized medians)')
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(FIG / 'segment_profile_heatmap.png', dpi=160)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    rfm, snapshot, tx = load_rfm()

    features = rfm[['recency_days', 'frequency', 'monetary', 'avg_order_value']].copy()
    features['frequency'] = np.log1p(features['frequency'])
    features['monetary'] = np.log1p(features['monetary'])
    features['avg_order_value'] = np.log1p(features['avg_order_value'])
    scaler = StandardScaler()
    X = scaler.fit_transform(features)

    kinfo = choose_k(X)
    rfm_k = run_kmeans(rfm, X, kinfo['best_k'])
    rfm_k, dbinfo = run_dbscan(rfm_k, X)

    prof_raw = rfm_k.groupby('cluster_kmeans').agg(
        customers=('customer_id', 'count'),
        recency_days=('recency_days', 'median'),
        frequency=('frequency', 'median'),
        monetary=('monetary', 'median'),
        avg_order_value=('avg_order_value', 'median'),
        total_revenue=('monetary', 'sum'),
    ).reset_index().rename(columns={'cluster_kmeans': 'segment_name'})
    prof_raw['revenue_share'] = prof_raw['total_revenue'] / prof_raw['total_revenue'].sum()
    prof_raw['customer_share'] = prof_raw['customers'] / prof_raw['customers'].sum()
    # deterministic naming by observed profile (transparent rules on this dataset)
    names = {}
    for _, row in prof_raw.iterrows():
        seg = int(row['segment_name'])
        r,f,m,aov = row['recency_days'], row['frequency'], row['monetary'], row['avg_order_value']
        if m > 5_000_000 and f >= 30:
            names[seg] = 'Champions (retain & upsell)'
        elif m > 1_000_000 and r >= 100:
            names[seg] = 'High-Value At Risk (win back)'
        elif f >= 12 and r < 100:
            names[seg] = 'Loyal Regulars (grow basket)'
        elif r < 120 and m < 500_000:
            names[seg] = 'New / Light Buyers (activate)'
        elif r >= 300:
            names[seg] = 'Dormant Low Value (low-cost nurture)'
        else:
            names[seg] = 'Hibernating Low-Spend (nurture)'
    rfm_k['persona'] = rfm_k['cluster_kmeans'].map(names)

    prof = rfm_k.groupby('persona').agg(
        customers=('customer_id', 'count'),
        recency_days=('recency_days', 'median'),
        frequency=('frequency', 'median'),
        monetary=('monetary', 'median'),
        avg_order_value=('avg_order_value', 'median'),
        total_revenue=('monetary', 'sum'),
    ).reset_index()
    prof['revenue_share'] = prof['total_revenue'] / prof['total_revenue'].sum()
    prof['customer_share'] = prof['customers'] / prof['customers'].sum()
    prof = prof.sort_values('total_revenue', ascending=False)
    cards = persona_cards(prof)

    rfm_k.to_csv(OUT / 'customer_segments.csv', index=False)
    prof.to_csv(OUT / 'segment_profiles.csv', index=False)
    pd.DataFrame(cards).to_csv(OUT / 'persona_cards.csv', index=False)

    km_sil = float(silhouette_score(X, rfm_k['cluster_kmeans']))
    db_clean = {k: (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in dbinfo.items() if k not in ('labels', 'score')}
    summary = {
        'snapshot_date': str(snapshot.date()),
        'n_customers': int(rfm_k['customer_id'].nunique()),
        'n_transactions_rows': int(len(tx)),
        'features_used': ['recency_days', 'frequency_log1p', 'monetary_log1p', 'avg_order_value_log1p'],
        'scaling': 'StandardScaler (after log1p on skewed features)',
        'kmeans': {'selected_k': kinfo['best_k'], 'silhouette': round(km_sil, 4), 'selection_table': kinfo['table']},
        'dbscan_comparison': db_clean,
        'segments': cards,
        'notes': [
            'Synthetic SME transaction data (seed=20261204) for demonstration; replace with a real transaction export using the same schema.',
            'Outliers are retained; skewed frequency/monetary/avg-order features are log1p-transformed before scaling and clustering.',
            'DBSCAN is included as a density-based comparison; K-means is used for final personas due to clearer segment coverage and interpretability.',
        ],
    }
    (OUT / 'metrics_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    make_figures(rfm_k, prof, kinfo['table'])

    lines = [
        '# SME customer segmentation summary',
        '',
        f"- Customers: {summary['n_customers']} (snapshot {summary['snapshot_date']})",
        f"- K-means k={summary['kmeans']['selected_k']} silhouette={summary['kmeans']['silhouette']}",
        f"- DBSCAN eps={db_clean.get('eps')} clusters={db_clean.get('n_clusters')} noise_rate={round((db_clean.get('noise_rate') or 0) * 100, 1)}%",
        '',
        '## Segments',
    ]
    for c in cards:
        lines.append(f"- {c['persona']}: {c['customers']} customers ({c['customer_share_pct']}%), {c['revenue_share_pct']}% revenue; R/F/M medians={c['median_recency_days']:.0f}d/{c['median_frequency']:.0f}/{c['median_monetary']:.0f}")
    (OUT / 'evaluation_summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')

    print(json.dumps({'k': kinfo['best_k'], 'silhouette': km_sil, 'dbscan': db_clean}, indent=2))
    for c in cards:
        print(c['persona'], '| customers', c['customers'], 'rev%', c['revenue_share_pct'])


if __name__ == '__main__':
    main()
