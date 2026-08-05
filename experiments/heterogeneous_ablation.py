"""
Heterogeneous vs unified missingness encoding comparison.

Compares three strategies:
  1. No indicators (imputation only)
  2. Unified indicators (ALL features get missingness indicators)
  3. Heterogeneous (Group A: NaN-as-absent, Group B: imputed + indicator)

Usage:
    python experiments/heterogeneous_ablation.py
"""
import sys, os, json, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score

from src.preprocessing import load_raw_data, StrokePreprocessor
from src.dca_scad import DCA_SCAD
from src.metrics import (quadratic_weighted_kappa, mean_absolute_error,
                          cohens_d, hedges_g, wilcoxon_signed_rank_test)

warnings.filterwarnings('ignore')

CONFIG = {
    'data_file': 'StrokeDataRepositoryV3.xlsx',
    'n_folds': 5,
    'n_repeats': 3,
    'random_state': 42,
    'output_dir': 'outputs/tables',
}
N_CLASSES = 5


def build_unified_features(raw_features):
    """Variant where ALL features (Group A AND Group B) get missingness indicators.

    Unified treatment: no distinction between NaN-as-absent and explicit missing.
    Every feature with any missingness gets an indicator.
    """
    # Start with base features and add indicators for everything with NaN
    # Group A comorbidities get an indicator too
    unified = dict(raw_features)
    from src.preprocessing import GROUP_A_NAMES
    for name in GROUP_A_NAMES:
        if name in unified:
            vals = unified[name].astype(float)
            unified[f'{name}_indicator'] = (vals == 0).astype(int)
    return unified


def build_heterogeneous_features(raw_features):
    """Heterogeneous treatment: Group A = NaN-as-absent, Group B = imputed+indicator.

    This is the default behaviour of StrokePreprocessor.
    """
    return dict(raw_features)


def build_noindicator_features(raw_features):
    """No indicators at all — just impute everything."""
    noind = dict(raw_features)
    # Remove all _miss, _unknown keys if present
    keys_to_remove = [k for k in noind if k.endswith('_miss') or k.endswith('_unknown')]
    for k in keys_to_remove:
        del noind[k]
    return noind


def run_variant(raw_features_variant, y, label):
    """Run 3x5-fold CV for a missingness encoding variant."""
    metrics = {'acc': [], 'mae': [], 'qwk': [], 'macro_f1': [],
               'bal_acc': [], 'nnz': []}
    n = len(y)

    for repeat in range(CONFIG['n_repeats']):
        cv = StratifiedKFold(n_splits=CONFIG['n_folds'], shuffle=True,
                             random_state=CONFIG['random_state'] + repeat * 100)
        for train_idx, test_idx in cv.split(np.zeros(n), y):
            Xr_tr = {k: v[train_idx] for k, v in raw_features_variant.items()
                     if isinstance(v, np.ndarray)}
            Xr_te = {k: v[test_idx] for k, v in raw_features_variant.items()
                     if isinstance(v, np.ndarray)}
            y_tr, y_te = y[train_idx], y[test_idx]

            pp = StrokePreprocessor(nonlinear=True)
            pp.fit(Xr_tr)
            X_train = pp.transform(Xr_tr)
            X_test = pp.transform(Xr_te)

            m = DCA_SCAD(lam=0.01, gamma=3.7, max_outer=30, init='ridge')
            m.fit(X_train, y_tr)
            preds = m.predict(X_test)

            metrics['acc'].append(accuracy_score(y_te, preds))
            metrics['mae'].append(mean_absolute_error(y_te, preds))
            metrics['qwk'].append(quadratic_weighted_kappa(y_te, preds, N_CLASSES))
            metrics['macro_f1'].append(
                f1_score(y_te, preds, average='macro', zero_division=0))
            metrics['bal_acc'].append(balanced_accuracy_score(y_te, preds))
            metrics['nnz'].append(m.nnz)

    return metrics


def main():
    print("=" * 70)
    print("HETEROGENEOUS vs UNIFIED vs NO-INDICATOR ABLATION")
    print("=" * 70)

    raw_features, y, _ = load_raw_data(CONFIG['data_file'])

    strategies = [
        ('No Indicators', build_noindicator_features(raw_features)),
        ('Unified', build_unified_features(raw_features)),
        ('Heterogeneous (proposed)', build_heterogeneous_features(raw_features)),
    ]

    all_results = {}
    for label, features_variant in strategies:
        print(f"\nRunning: {label} ...")
        all_results[label] = run_variant(features_variant, y, label)

    # Print table
    print(f"\n{'=' * 70}")
    print("RESULTS")
    print(f"{'=' * 70}")
    print(f"\n{'Strategy':<30s} {'QWK':>10s} {'Acc':>8s} {'MAE':>8s} "
          f"{'Macro-F1':>9s} {'BalAcc':>8s} {'NNZ':>6s}")
    print("-" * 85)
    for label, _ in strategies:
        r = all_results[label]
        print(f"{label:<30s} {np.mean(r['qwk']):.4f}±{np.std(r['qwk']):.3f} "
              f"{np.mean(r['acc']):.4f} {np.mean(r['mae']):.4f} "
              f"{np.mean(r['macro_f1']):.4f} {np.mean(r['bal_acc']):.4f} "
              f"{np.mean(r['nnz']):.0f}")

    # Pairwise tests
    print(f"\n{'=' * 70}")
    print("PAIRWISE COMPARISONS (Wilcoxon on QWK across folds)")
    print(f"{'=' * 70}")
    names = [s[0] for s in strategies]
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = all_results[names[i]]['qwk'], all_results[names[j]]['qwk']
            _, p = wilcoxon_signed_rank_test(a, b)
            d = cohens_d(a, b)
            g = hedges_g(a, b)
            print(f"  {names[i]} vs {names[j]}: "
                  f"Hedges' g = {g:.3f}, Wilcoxon p = {p:.4f}")

    # Save
    os.makedirs(CONFIG['output_dir'], exist_ok=True)
    output_file = os.path.join(CONFIG['output_dir'], 'heterogeneous_results.json')
    serializable = {}
    for label, metrics in all_results.items():
        serializable[label] = {k: v for k, v in metrics.items()}
    with open(output_file, 'w') as f:
        json.dump(serializable, f, indent=2, default=lambda x: x.tolist() if hasattr(x, 'tolist') else float(x))
    print(f"\nSaved to {output_file}")


if __name__ == '__main__':
    main()
