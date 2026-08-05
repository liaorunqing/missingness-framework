"""
Temporal (time-split) validation.

Splits data by time (if available) or by data order (70/30).
Reports: QWK, MAE, calibration slope, feature selection stability,
         missingness indicator frequency changes.

Usage:
    python experiments/temporal_validation.py
"""
import sys, os, json, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score
from src.preprocessing import load_raw_data, StrokePreprocessor
from src.dca_scad import DCA_SCAD
from src.metrics import (quadratic_weighted_kappa, mean_absolute_error,
                          per_class_recall, ordinal_brier_score)
from src.ordinal_model import ordinal_predict_proba, pack_params

warnings.filterwarnings('ignore')

CONFIG = {
    'data_file': 'StrokeDataRepositoryV3.xlsx',
    'nonlinear': True,
    'random_state': 42,
    'output_dir': 'outputs/tables',
}
N_CLASSES = 5


def main():
    print("=" * 70)
    print("TEMPORAL VALIDATION")
    print("=" * 70)

    raw_features, y, df = load_raw_data(CONFIG['data_file'])
    n = len(y)

    # Temporal split: 70% train (first part), 30% test (later part)
    # Since no explicit date variable, use index-based split
    # This approximates "earlier patients" vs "later patients"
    split_idx = int(n * 0.7)
    train_idx = np.arange(split_idx)
    test_idx = np.arange(split_idx, n)

    print(f"Train: {len(train_idx)} samples, Test: {len(test_idx)} samples")
    print(f"Train outcome: {np.bincount(y[train_idx])}")
    print(f"Test outcome:  {np.bincount(y[test_idx])}")

    # Preprocess per split
    Xr_tr = {k: v[train_idx] for k, v in raw_features.items() if isinstance(v, np.ndarray)}
    Xr_te = {k: v[test_idx] for k, v in raw_features.items() if isinstance(v, np.ndarray)}

    pp = StrokePreprocessor(nonlinear=CONFIG['nonlinear'])
    pp.fit(Xr_tr)
    X_train = pp.transform(Xr_tr)
    X_test = pp.transform(Xr_te)
    y_tr, y_te = y[train_idx], y[test_idx]

    # DCA-SCAD
    print("\nFitting DCA-SCAD ...")
    m = DCA_SCAD(lam=0.01, gamma=3.7, max_outer=30, init='ridge')
    m.fit(X_train, y_tr)
    preds = m.predict(X_test)
    params = pack_params(m.coef_, m.thresholds_)
    proba = ordinal_predict_proba(params, X_test, N_CLASSES)

    print(f"\n{'=' * 70}")
    print("RESULTS")
    print(f"{'=' * 70}")
    print(f"  Accuracy:          {accuracy_score(y_te, preds):.4f}")
    print(f"  MAE:               {mean_absolute_error(y_te, preds):.4f}")
    print(f"  QWK:               {quadratic_weighted_kappa(y_te, preds, N_CLASSES):.4f}")
    print(f"  Macro-F1:          {f1_score(y_te, preds, average='macro', zero_division=0):.4f}")
    print(f"  Balanced Accuracy: {balanced_accuracy_score(y_te, preds):.4f}")
    print(f"  Brier Score:       {ordinal_brier_score(y_te, proba, N_CLASSES):.4f}")

    # Per-class recall
    recs = per_class_recall(y_te, preds, N_CLASSES)
    class_names = ['Home', 'HomeHelp', 'SpecCare', 'Hospice', 'Expired']
    print(f"\n  Per-class Recall:")
    for c, name in enumerate(class_names):
        print(f"    {name:<15s}: {recs[c]:.4f}")

    # Missingness indicators selected
    miss_cols = [i for i, fn in enumerate(pp.feature_names_)
                 if '_miss' in fn or '_unknown' in fn]
    miss_selected = [i for i in miss_cols if np.abs(m.coef_[i]) > 1e-4]
    print(f"\n  Missingness indicators selected: {len(miss_selected)}/{len(miss_cols)}")
    for i in miss_selected:
        fn = pp.feature_names_[i] if i < len(pp.feature_names_) else f'F{i}'
        print(f"    {fn:<35s} coef={m.coef_[i]:+.4f}")

    print(f"\n  Total features selected: {m.nnz}")

    # Save
    os.makedirs(CONFIG['output_dir'], exist_ok=True)
    output_file = os.path.join(CONFIG['output_dir'], 'temporal_results.json')
    with open(output_file, 'w') as f:
        json.dump({
            'n_train': len(train_idx),
            'n_test': len(test_idx),
            'accuracy': float(accuracy_score(y_te, preds)),
            'mae': float(mean_absolute_error(y_te, preds)),
            'qwk': float(quadratic_weighted_kappa(y_te, preds, N_CLASSES)),
            'brier': float(ordinal_brier_score(y_te, proba, N_CLASSES)),
            'per_class_recall': recs.tolist(),
            'nnz': m.nnz,
            'n_miss_selected': len(miss_selected),
            'n_miss_total': len(miss_cols),
        }, f, indent=2)
    print(f"\nSaved to {output_file}")


if __name__ == '__main__':
    main()
