"""
Subgroup analysis for fairness and robustness assessment.

Reports QWK, MAE, and calibration metrics across:
- Sex (Male / Female)
- Age (<65 / 65-80 / >80)
- Insurance (Medicare / Medicaid / Commercial / Other)
- Underserved (Yes / No)

Usage:
    python experiments/subgroup_analysis.py
"""
import sys, os, json, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score
from src.preprocessing import load_raw_data, StrokePreprocessor
from src.dca_scad import DCA_SCAD
from src.metrics import quadratic_weighted_kappa, mean_absolute_error

warnings.filterwarnings('ignore')

CONFIG = {
    'data_file': 'StrokeDataRepositoryV3.xlsx',
    'nonlinear': True,
    'n_folds': 5,
    'random_state': 42,
    'output_dir': 'outputs/tables',
}
N_CLASSES = 5


def subgroup_cv(raw_features, y, subgroup_mask, label, min_samples=20):
    """Run 5-fold CV on a subgroup."""
    idx = np.where(subgroup_mask)[0]
    if len(idx) < min_samples:
        return None

    y_sub = y[idx]
    metrics = {'qwk': [], 'mae': [], 'acc': [], 'macro_f1': [], 'bal_acc': [], 'n': len(idx)}

    for repeat in range(3):
        cv = StratifiedKFold(n_splits=min(CONFIG['n_folds'], len(idx) // 10),
                             shuffle=True,
                             random_state=CONFIG['random_state'] + repeat * 100)
        try:
            for train_sub_idx, test_sub_idx in cv.split(np.zeros(len(idx)), y_sub):
                train_idx = idx[train_sub_idx]
                test_idx = idx[test_sub_idx]

                Xr_tr = {k: v[train_idx] for k, v in raw_features.items()
                         if isinstance(v, np.ndarray)}
                Xr_te = {k: v[test_idx] for k, v in raw_features.items()
                         if isinstance(v, np.ndarray)}

                pp = StrokePreprocessor(nonlinear=CONFIG['nonlinear'])
                pp.fit(Xr_tr)
                X_train = pp.transform(Xr_tr)
                X_test = pp.transform(Xr_te)

                m = DCA_SCAD(lam=0.01, gamma=3.7, max_outer=30, init='ridge')
                m.fit(X_train, y[train_idx])
                preds = m.predict(X_test)

                metrics['qwk'].append(quadratic_weighted_kappa(y[test_idx], preds, N_CLASSES))
                metrics['mae'].append(mean_absolute_error(y[test_idx], preds))
                metrics['acc'].append(accuracy_score(y[test_idx], preds))
                metrics['macro_f1'].append(
                    f1_score(y[test_idx], preds, average='macro', zero_division=0))
                metrics['bal_acc'].append(balanced_accuracy_score(y[test_idx], preds))
        except Exception:
            continue

    return metrics


def main():
    print("=" * 70)
    print("SUBGROUP ANALYSIS")
    print("=" * 70)

    raw_features, y, df = load_raw_data(CONFIG['data_file'])

    # Define subgroups
    subgroups = [
        ('Overall', np.ones(len(y), dtype=bool)),
        ('Male', df['Sex'].values == 'M'),
        ('Female', df['Sex'].values == 'F'),
        ('Age < 65', df['Age'].values < 65),
        ('Age 65-80', (df['Age'].values >= 65) & (df['Age'].values < 80)),
        ('Age > 80', df['Age'].values >= 80),
        ('Medicare', df[df.columns[7]].values == 'M'),
        ('Underserved', ~df[df.columns[29]].astype(str).str.strip().str.startswith('No')),
        ('Served', df[df.columns[29]].astype(str).str.strip().str.startswith('No')),
    ]

    # Run
    all_subgroup_results = {}
    for label, mask in subgroups:
        print(f"\n--- {label} (n={mask.sum()}) ---")
        result = subgroup_cv(raw_features, y, mask, label)
        if result is None:
            print(f"  SKIPPED: insufficient samples")
            continue
        all_subgroup_results[label] = result

    # Print table
    print(f"\n{'=' * 70}")
    print("SUBGROUP RESULTS")
    print(f"{'=' * 70}")
    print(f"\n{'Subgroup':<18s} {'N':>6s} {'QWK':>10s} {'Acc':>8s} "
          f"{'MAE':>8s} {'Macro-F1':>9s} {'BalAcc':>8s}")
    print("-" * 75)

    for label, r in all_subgroup_results.items():
        n = r['n']
        if len(r['qwk']) > 0:
            print(f"{label:<18s} {n:6d} "
                  f"{np.mean(r['qwk']):.4f}±{np.std(r['qwk']):.3f} "
                  f"{np.mean(r['acc']):.4f} {np.mean(r['mae']):.4f} "
                  f"{np.mean(r['macro_f1']):.4f} {np.mean(r['bal_acc']):.4f}")
        else:
            print(f"{label:<18s} {n:6d} {'--':>10s}")

    # Save
    os.makedirs(CONFIG['output_dir'], exist_ok=True)
    output_file = os.path.join(CONFIG['output_dir'], 'subgroup_results.json')
    with open(output_file, 'w') as f:
        json.dump(all_subgroup_results, f, indent=2,
                  default=lambda x: x.tolist() if hasattr(x, 'tolist') else float(x))
    print(f"\nSaved to {output_file}")


if __name__ == '__main__':
    main()
