"""Synthetic data v3: lightweight, fast version with key experiments."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from dcim_net import (DCIMNet, train_dcim_net, evaluate_dcim_net)


def generate_nonlinear(n_samples=3000, n_domains=5, seed=42, informativeness=0.5):
    """Fast non-linear synthetic data generator."""
    rng = np.random.RandomState(seed)
    d_clin, n_comorb, n_lab, d_struct = 6, 5, 4, 12
    info = np.clip(informativeness, 0.0, 1.0)

    L = rng.randn(d_clin, d_clin) * 0.3
    cov = L @ L.T + np.eye(d_clin) * 0.7
    z = rng.multivariate_normal(np.zeros(d_clin), cov, size=n_samples)

    Xc = np.zeros((n_samples, d_struct))
    Xc[:, 0] = z[:, 0] * 2 + np.tanh(z[:, 3]) + rng.randn(n_samples) * 0.15
    Xc[:, 1] = z[:, 3] * 1.5 + rng.randn(n_samples) * 0.25
    Xc[:, 2] = z[:, 0] * z[:, 3] + rng.randn(n_samples) * 0.2
    Xc[:, 3] = np.exp(z[:, 1] * 0.4) + rng.randn(n_samples) * 0.25
    Xc[:, 4] = z[:, 4] * 1.8 + rng.randn(n_samples) * 0.2
    Xc[:, 5] = np.abs(z[:, 1]) * z[:, 4] + rng.randn(n_samples) * 0.25
    Xc[:, 6] = z[:, 2] * 2 + np.sin(z[:, 0]) + rng.randn(n_samples) * 0.2
    Xc[:, 7] = z[:, 2] * z[:, 5] + rng.randn(n_samples) * 0.25
    Xc[:, 8] = z[:, 5] * 1.5 + rng.randn(n_samples) * 0.2
    Xc[:, 9] = z[:, 4] * 2 + z[:, 1] * 0.5 + rng.randn(n_samples) * 0.25
    Xc[:, 10] = np.maximum(z[:, 4], 0) * np.maximum(z[:, 0], 0) + rng.randn(n_samples) * 0.2
    Xc[:, 11] = z[:, 0] * 1.5 + rng.randn(n_samples) * 0.25

    # Domains
    ds = rng.dirichlet(np.ones(n_domains) * 2) * n_samples
    ds = ds.astype(int); ds[-1] = n_samples - ds[:-1].sum()
    domains = np.concatenate([np.full(s, i) for i, s in enumerate(ds)])
    rng.shuffle(domains)
    dshift = rng.randn(n_domains, d_struct) * 0.3
    for d in range(n_domains):
        Xc[domains == d] += dshift[d]

    # Outcome (non-linear)
    logit_y = (z[:, 0] * 2.5 + np.tanh(z[:, 0] * z[:, 3]) * 1.5 +
               z[:, 5] * 0.8 + np.abs(z[:, 0]) * z[:, 5] * 0.6 +
               (z[:, 4] > 0.5) * 0.5 + rng.randn(n_samples) * 0.8)
    y = (rng.rand(n_samples) < 1/(1+np.exp(-logit_y+1.0))).astype(np.int64)

    # Missingness: Mechanism A (comorbidity recording)
    rq = -z[:, 4] * info * 1.5 + rng.randn(n_samples) * (1 - info * 0.5)
    for d in range(n_domains):
        rq[domains == d] += rng.uniform(-0.5, 0.5)
    th = rng.uniform(-0.8, 0.8, size=n_comorb)
    Mc = np.zeros((n_samples, n_comorb), dtype=np.float32)
    for j in range(n_comorb):
        p = 1 / (1 + np.exp(-(rq + th[j]) * 1.5))
        Mc[:, j] = (rng.rand(n_samples) < p).astype(np.float32)

    # Missingness: Mechanism B (lab ordering)
    uf = z[:, 5] * info * 2.0 + z[:, 0] * info * 1.0 + rng.randn(n_samples) * (1 - info * 0.3)
    st = rng.uniform(1.0, 3.0, size=n_lab)
    bs = rng.uniform(-0.5, 0.5, size=n_lab)
    Ml = np.zeros((n_samples, n_lab), dtype=np.float32)
    for j in range(n_lab):
        p = 1 / (1 + np.exp(-(-(uf * st[j] + bs[j]))))
        Ml[:, j] = (rng.rand(n_samples) < p).astype(np.float32)

    # NaN version
    Xn = Xc.copy()
    for j in range(min(n_comorb, d_struct)):
        Xn[Mc[:, j] == 1, j] = np.nan
    for j in range(n_comorb, min(n_comorb + n_lab, d_struct)):
        Xn[Ml[:, j - n_comorb] == 1, j] = np.nan

    return {
        'X': Xn.astype(np.float32), 'X_clean': Xc.astype(np.float32),
        'M_comorb': Mc, 'M_lab': Ml,
        'M_all': np.concatenate([Mc, Ml], axis=1),
        'y': y, 'domains': domains,
        'n_comorb': n_comorb, 'n_lab': n_lab, 'd_struct': d_struct,
    }


def quick_eval(data, device='cpu', seed=42):
    """Fast evaluation of all methods."""
    X, Xc = data['X'], data['X_clean']
    Mc, Ml, Ma = data['M_comorb'], data['M_lab'], data['M_all']
    y, domains = data['y'], data['domains']

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
    tr_idx, te_idx = next(sss.split(np.zeros(len(y)), domains))
    X_tr, X_te = X[tr_idx], X[te_idx]
    Xc_tr, Xc_te = Xc[tr_idx], Xc[te_idx]
    Mc_tr, Mc_te = Mc[tr_idx], Mc[te_idx]
    Ml_tr, Ml_te = Ml[tr_idx], Ml[te_idx]
    Ma_tr, Ma_te = Ma[tr_idx], Ma[te_idx]
    y_tr, y_te = y[tr_idx], y[te_idx]
    sc = StandardScaler()

    r = {}

    # Oracle LR
    lr = LogisticRegression(max_iter=2000, random_state=seed)
    lr.fit(sc.fit_transform(Xc_tr), y_tr)
    r['Oracle'] = roc_auc_score(y_te, lr.predict_proba(sc.transform(Xc_te))[:, 1])

    # Impute
    imp = SimpleImputer(strategy='median')
    X_tr_imp = imp.fit_transform(X_tr); X_te_imp = imp.transform(X_te)

    # ERM-Median
    lr.fit(sc.fit_transform(X_tr_imp), y_tr)
    r['ERM-Med'] = roc_auc_score(y_te, lr.predict_proba(sc.transform(X_te_imp))[:, 1])

    # NaiveConcat
    X_tr_c = np.concatenate([X_tr_imp, Ma_tr], axis=1)
    X_te_c = np.concatenate([X_te_imp, Ma_te], axis=1)
    lr.fit(sc.fit_transform(X_tr_c), y_tr)
    r['NaiveConcat'] = roc_auc_score(y_te, lr.predict_proba(sc.transform(X_te_c))[:, 1])

    # MICE
    mice = IterativeImputer(max_iter=10, random_state=seed)
    X_tr_m = mice.fit_transform(X_tr); X_te_m = mice.transform(X_te)
    lr.fit(sc.fit_transform(X_tr_m), y_tr)
    r['MICE'] = roc_auc_score(y_te, lr.predict_proba(sc.transform(X_te_m))[:, 1])

    # DCIM-Net (fast: 100 epochs)
    n_tr = len(X_tr_imp)
    val_idx = np.random.RandomState(seed).choice(n_tr, size=int(0.2*n_tr), replace=False)
    tr_sub = np.array([i for i in range(n_tr) if i not in val_idx])
    model = DCIMNet(
        d_input=data['d_struct'], n_comorb=Mc.shape[1], n_lab=Ml.shape[1],
        d_embed=8, d_model=32, n_heads=4, n_miss_layers=2, n_tasks=2,
        n_classes_task=[2, 2], dropout=0.15,
    ).to(device)
    model, _ = train_dcim_net(
        model, X_tr_imp[tr_sub], Mc_tr[tr_sub], Ml_tr[tr_sub],
        y_tr[tr_sub], y_tr[tr_sub],
        X_tr_imp[val_idx], Mc_tr[val_idx], Ml_tr[val_idx],
        y_tr[val_idx], y_tr[val_idx],
        epochs=100, lambda_contrast=0.1, batch_size=128,
        lr=1e-3, weight_decay=2e-4, patience=25, device=device, verbose=False
    )
    res = evaluate_dcim_net(model, X_te_imp, Mc_te, Ml_te, y_te, device=device)
    r['DCIM-Net'] = res['auc']

    return r


def main():
    device = 'cpu'
    print('=' * 70)
    print('SYNTHETIC V3: Fast validation experiments')
    print('=' * 70)

    # EXP 1: Informativeness sweep (3 levels, 5 runs each = 15 runs)
    print('\n[EXP 1] Informativeness Sweep (info=0, 0.5, 1.0)')
    print('-' * 50)
    info_levels = [0.0, 0.5, 1.0]
    n_runs = 5
    methods = ['Oracle', 'ERM-Med', 'MICE', 'NaiveConcat', 'DCIM-Net']

    results = {i: {m: [] for m in methods} for i in info_levels}
    for info in info_levels:
        for run in range(n_runs):
            data = generate_nonlinear(seed=500+run, informativeness=info)
            res = quick_eval(data, device=device, seed=500+run)
            for m in methods:
                results[info][m].append(res[m])
        print(f'  info={info:.1f}: ', end='')
        for m in methods:
            v = np.mean(results[info][m])
            print(f'{m}={v:.4f}  ', end='')
        # Key metric
        cat = np.mean(results[info]['NaiveConcat'])
        dci = np.mean(results[info]['DCIM-Net'])
        erm = np.mean(results[info]['ERM-Med'])
        mice = np.mean(results[info]['MICE'])
        print(f'| Concat-ERM={cat-erm:+.4f}  DCIM-Concat={dci-cat:+.4f}  MICE-ERM={mice-erm:+.4f}')

    # EXP 2: Sample size sweep (info=0.75)
    print('\n[EXP 2] Sample Size Sweep (info=0.75)')
    print('-' * 50)
    for n in [500, 1000, 2000, 4000]:
        erms, cats, dcis = [], [], []
        for run in range(3):
            data = generate_nonlinear(n_samples=n, seed=600+run, informativeness=0.75)
            res = quick_eval(data, device=device, seed=600+run)
            erms.append(res['ERM-Med']); cats.append(res['NaiveConcat']); dcis.append(res['DCIM-Net'])
        print(f'  N={n:>5d}: ERM={np.mean(erms):.4f}  Concat={np.mean(cats):.4f}  '
              f'DCIM={np.mean(dcis):.4f}  Concat-ERM={np.mean(cats)-np.mean(erms):+.4f}  '
              f'DCIM-Concat={np.mean(dcis)-np.mean(cats):+.4f}')

    # Save
    os.makedirs('results', exist_ok=True)
    rows = []
    for info in info_levels:
        for m in methods:
            for v in results[info][m]:
                rows.append({'experiment': 'informativeness', 'info': info,
                            'method': m, 'auc': v})
    pd.DataFrame(rows).to_csv('results/synthetic_v3.csv', index=False)
    print('\nSaved to results/synthetic_v3.csv')
    print('Done!')


if __name__ == '__main__':
    main()
