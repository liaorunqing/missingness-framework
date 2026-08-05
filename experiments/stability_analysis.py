"""
Bootstrap stability analysis (500 resamples).

Reports:
- Mean pairwise Jaccard index
- Selection probability per feature
- Coefficient mean, std, sign stability
- 95% bootstrap confidence intervals

Usage:
    python experiments/stability_analysis.py
"""
import sys, os, json, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from sklearn.preprocessing import StandardScaler

from src.preprocessing import load_raw_features_df
from src.dca_scad import DCA_SCAD

warnings.filterwarnings('ignore')

CONFIG = {
    'data_file': 'StrokeDataRepositoryV3.xlsx',
    'n_bootstrap': 500,
    'random_state': 42,
    'output_dir': 'outputs/tables',
}


def main():
    print("=" * 70)
    print(f"BOOTSTRAP STABILITY ANALYSIS ({CONFIG['n_bootstrap']} resamples)")
    print("=" * 70)

    # Fit preprocessor on full data for bootstrap stability
    # (bootstrap resamples from already-preprocessed data)
    X, y, feature_names, pp = load_raw_features_df(
        CONFIG['data_file'], nonlinear=True)
    n, p = X.shape
    rng = np.random.RandomState(CONFIG['random_state'])

    selected_sets = []
    coef_matrix = np.zeros((CONFIG['n_bootstrap'], p))

    for b in range(CONFIG['n_bootstrap']):
        idx = rng.choice(n, size=n, replace=True)
        X_boot, y_boot = X[idx], y[idx]

        # Re-standardize within bootstrap
        sc = StandardScaler()
        X_boot_s = sc.fit_transform(X_boot)

        m = DCA_SCAD(lam=0.01, gamma=3.7, max_outer=30, init='ridge')
        m.fit(X_boot_s, y_boot)

        coef_matrix[b] = m.coef_
        selected_sets.append(set(np.where(np.abs(m.coef_) > 1e-4)[0]))

        if (b + 1) % 100 == 0:
            print(f"  {b + 1}/{CONFIG['n_bootstrap']} ...")

    # Pairwise Jaccard
    jaccards = []
    for i in range(CONFIG['n_bootstrap']):
        for j in range(i + 1, min(i + 50, CONFIG['n_bootstrap'])):
            union = len(selected_sets[i] | selected_sets[j])
            inter = len(selected_sets[i] & selected_sets[j])
            jaccards.append(inter / max(union, 1))

    mean_jaccard = np.mean(jaccards)
    std_jaccard = np.std(jaccards)

    # Selection frequency
    sel_freq = np.zeros(p)
    for s in selected_sets:
        for idx in s:
            sel_freq[idx] += 1
    sel_freq /= CONFIG['n_bootstrap']

    # Coefficient statistics
    coef_mean = coef_matrix.mean(axis=0)
    coef_std = coef_matrix.std(axis=0, ddof=1)
    coef_ci_low = np.percentile(coef_matrix, 2.5, axis=0)
    coef_ci_high = np.percentile(coef_matrix, 97.5, axis=0)
    sign_stability = np.mean(coef_matrix > 0, axis=0)
    sign_stability = np.maximum(sign_stability, 1 - sign_stability)

    # Print results
    print(f"\n{'=' * 70}")
    print("RESULTS")
    print(f"{'=' * 70}")
    print(f"  Mean pairwise Jaccard: {mean_jaccard:.4f} ± {std_jaccard:.4f}")
    print(f"  Features selected in >=80% bootstraps: {np.sum(sel_freq >= 0.8)}/{p}")
    print(f"  Features selected in >=50% bootstraps: {np.sum(sel_freq >= 0.5)}/{p}")
    print(f"  Features selected in 100% bootstraps:  {np.sum(sel_freq >= 0.99)}/{p}")

    print(f"\n  Top 15 most stable features:")
    print(f"  {'Rank':<5s} {'Feature':<35s} {'Freq':>7s} {'Coef':>10s} "
          f"{'CI Low':>10s} {'CI High':>10s} {'SignStab':>8s} {'Type':<12s}")
    print(f"  {'-'*5} {'-'*35} {'-'*7} {'-'*10} {'-'*10} {'-'*10} {'-'*8} {'-'*12}")

    top_indices = np.argsort(-sel_freq)[:15]
    for rank, idx in enumerate(top_indices):
        name = feature_names[idx][:35] if idx < len(feature_names) else f'Feat_{idx}'
        ftype = 'Missingness' if ('_miss' in name or '_unknown' in name) else \
                'Comorbidity' if name in ('Aspirin', 'HTN_meds', 'Hyperlipidemia',
                                           'Diabetes', 'Depression', 'Anticoagulant') else \
                'Nonlinear' if ('spline' in name or 'log' in name or 'x_Age' in name) else \
                'Clinical'
        print(f"  {rank + 1:<5d} {name:<35s} {sel_freq[idx]:.3f}  "
              f"{coef_mean[idx]:+.4f}  {coef_ci_low[idx]:+.4f}  "
              f"{coef_ci_high[idx]:+.4f}  {sign_stability[idx]:.3f}   "
              f"{ftype:<12s}")

    # Save
    os.makedirs(CONFIG['output_dir'], exist_ok=True)
    output_file = os.path.join(CONFIG['output_dir'], 'stability_results.json')
    with open(output_file, 'w') as f:
        json.dump({
            'mean_jaccard': float(mean_jaccard),
            'std_jaccard': float(std_jaccard),
            'n_bootstrap': CONFIG['n_bootstrap'],
            'sel_freq': sel_freq.tolist(),
            'coef_mean': coef_mean.tolist(),
            'coef_std': coef_std.tolist(),
            'coef_ci_low': coef_ci_low.tolist(),
            'coef_ci_high': coef_ci_high.tolist(),
            'sign_stability': sign_stability.tolist(),
            'feature_names': feature_names,
        }, f, indent=2)
    print(f"\nSaved to {output_file}")


if __name__ == '__main__':
    main()
