"""
Main experiment: nested cross-validation with all model comparisons.

Generates the primary results table for the paper.
Uses STRICT fold-internal preprocessing (no leakage).

Usage:
    python experiments/main_cv.py
"""
import sys, os, json, time, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from sklearn.model_selection import StratifiedKFold, ParameterGrid
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score

from src.preprocessing import load_raw_data, StrokePreprocessor
from src.dca_scad import DCA_SCAD
from src.baselines import (OrdinalL1, OrdinalL2, OrdinalMCP,
                            fit_gbm, fit_rf, fit_xgboost)
from src.metrics import (quadratic_weighted_kappa, mean_absolute_error,
                          per_class_recall, per_class_precision,
                          cohens_d, hedges_g)

warnings.filterwarnings('ignore')

# ===========================================================================
# Configuration
# ===========================================================================
CONFIG = {
    'data_file': 'StrokeDataRepositoryV3.xlsx',
    'nonlinear': True,
    'n_outer_folds': 5,
    'n_outer_repeats': 5,
    'n_inner_folds': 3,
    'random_state': 42,
    'lam_candidates': [0.0001, 0.0005, 0.001, 0.003, 0.005, 0.01, 0.03, 0.05, 0.1],
    'output_dir': 'outputs/tables',
}

N_CLASSES = 5


# ===========================================================================
# Model factory
# ===========================================================================

def fit_model(model_name, X_train, y_train, lam=None):
    """Fit a model and return (model, predictions_on_train)."""
    if model_name == 'DCA-SCAD':
        m = DCA_SCAD(lam=lam or 0.01, gamma=3.7, max_outer=30, init='ridge')
        m.fit(X_train, y_train)
        return m

    elif model_name == 'DCA-MCP':
        m = OrdinalMCP(lam=lam or 0.01, gamma=3.0, max_outer=30, init='ridge')
        m.fit(X_train, y_train)
        return m

    elif model_name == 'Ordinal-L1':
        m = OrdinalL1(lam=lam or 0.01)
        m.fit(X_train, y_train)
        return m

    elif model_name == 'Ordinal-L2':
        m = OrdinalL2(alpha=lam or 0.01)
        m.fit(X_train, y_train)
        return m

    elif model_name == 'GBM':
        class GBMWrapper:
            def __init__(self):
                self.coef_ = None
            def fit(self, X, y):
                from sklearn.ensemble import GradientBoostingClassifier
                self._gbm = GradientBoostingClassifier(
                    n_estimators=200, max_depth=5, learning_rate=0.1,
                    random_state=CONFIG['random_state'])
                self._gbm.fit(X, y)
                self.n_classes_ = 5
                return self
            def predict(self, X):
                return self._gbm.predict(X)
        m = GBMWrapper()
        m.fit(X_train, y_train)
        return m

    elif model_name == 'RandomForest':
        class RFWrapper:
            def __init__(self):
                self.coef_ = None
            def fit(self, X, y):
                self._rf = fit_rf(X, y, X, n_estimators=200, max_depth=10,
                                  random_state=CONFIG['random_state'])[1]
                self.n_classes_ = 5
                return self
            def predict(self, X):
                return self._rf.predict(X)
        m = RFWrapper()
        m.fit(X_train, y_train)
        return m

    elif model_name == 'XGBoost':
        class XGBWrapper:
            def __init__(self):
                self.coef_ = None
            def fit(self, X, y):
                self._xgb = fit_xgboost(X, y, X, n_estimators=200, max_depth=5,
                                        learning_rate=0.1,
                                        random_state=CONFIG['random_state'])[1]
                self.n_classes_ = 5
                return self
            def predict(self, X):
                return self._xgb.predict(X)
        m = XGBWrapper()
        m.fit(X_train, y_train)
        return m

    else:
        raise ValueError(f"Unknown model: {model_name}")


# ===========================================================================
# Nested CV
# ===========================================================================

def nested_cv_single_fold(X_raw, y, train_idx, test_idx, model_name,
                           n_inner_folds=3, lam_candidates=None):
    """Run one fold of nested CV.

    Inner loop: select lambda via 3-fold CV on training data.
    Outer loop: evaluate on held-out test fold.

    ALL preprocessing happens inside.
    """
    X_raw_train = {k: v[train_idx] for k, v in X_raw.items()}
    X_raw_test = {k: v[test_idx] for k, v in X_raw.items()}
    y_train, y_test = y[train_idx], y[test_idx]
    n_train, n_test = len(y_train), len(y_test)

    # ---- Preprocessing on training fold only ----
    pp = StrokePreprocessor(nonlinear=CONFIG['nonlinear'])
    X_train = pp.fit_transform(X_raw_train)
    X_test = pp.transform(X_raw_test)

    # ---- Inner CV for lambda selection (if applicable) ----
    if lam_candidates and model_name in ('DCA-SCAD', 'DCA-MCP', 'Ordinal-L1'):
        inner_cv = StratifiedKFold(
            n_splits=n_inner_folds, shuffle=True,
            random_state=CONFIG['random_state'])
        best_lam = None
        best_score = -np.inf
        for lam in lam_candidates:
            fold_scores = []
            for itr, iva in inner_cv.split(X_train, y_train):
                m = fit_model(model_name, X_train[itr], y_train[itr], lam=lam)
                preds = m.predict(X_train[iva])
                fold_scores.append(quadratic_weighted_kappa(y_train[iva], preds))
            mean_qwk = np.mean(fold_scores)
            if mean_qwk > best_score:
                best_score = mean_qwk
                best_lam = lam
        lam_selected = best_lam
    else:
        lam_selected = None

    # ---- Fit final model on full training fold ----
    m = fit_model(model_name, X_train, y_train, lam=lam_selected)
    preds = m.predict(X_test)

    # ---- Metrics ----
    metrics = {
        'acc': accuracy_score(y_test, preds),
        'mae': mean_absolute_error(y_test, preds),
        'qwk': quadratic_weighted_kappa(y_test, preds, n_classes=N_CLASSES),
        'macro_f1': f1_score(y_test, preds, average='macro', zero_division=0),
        'bal_acc': balanced_accuracy_score(y_test, preds),
        'per_class_recall': per_class_recall(y_test, preds, N_CLASSES).tolist(),
        'per_class_precision': per_class_precision(y_test, preds, N_CLASSES).tolist(),
        'nnz': int(getattr(m, 'nnz', 0)) if hasattr(m, 'nnz') else 0,
        'n_train': n_train,
        'n_test': n_test,
    }
    return metrics, m


# ===========================================================================
# Main
# ===========================================================================

def main():
    print("=" * 70)
    print("MAIN EXPERIMENT: Nested CV with Fold-Internal Preprocessing")
    print("=" * 70)

    # Load raw data once
    raw_features, y, df = load_raw_data(CONFIG['data_file'])
    n_samples = len(y)
    print(f"\nDataset: {n_samples} samples, {len(raw_features)} raw features")
    print(f"Outcome distribution: {np.bincount(y)}")
    print(f"Majority baseline: {np.max(np.bincount(y)) / n_samples:.4f}")

    # Models to compare
    models_to_run = [
        'DCA-SCAD', 'DCA-MCP', 'Ordinal-L1', 'Ordinal-L2',
        'GBM', 'RandomForest',
    ]

    # Try optional models
    try:
        import xgboost
        models_to_run.append('XGBoost')
    except ImportError:
        print("(XGBoost not installed — skipping)")

    # Nested CV
    all_results = {m: {
        'acc': [], 'mae': [], 'qwk': [], 'macro_f1': [], 'bal_acc': [],
        'per_class_recall': [], 'per_class_precision': [], 'nnz': [],
        'n_train': [], 'n_test': [],
    } for m in models_to_run}

    outer_cv = StratifiedKFold(
        n_splits=CONFIG['n_outer_folds'], shuffle=True,
        random_state=CONFIG['random_state'])

    fold_num = 0
    start_time = time.time()

    for repeat in range(CONFIG['n_outer_repeats']):
        outer_cv = StratifiedKFold(
            n_splits=CONFIG['n_outer_folds'], shuffle=True,
            random_state=CONFIG['random_state'] + repeat * 100)
        for train_idx, test_idx in outer_cv.split(np.zeros(n_samples), y):
            fold_num += 1
            for model_name in models_to_run:
                try:
                    metrics, _ = nested_cv_single_fold(
                        raw_features, y, train_idx, test_idx, model_name,
                        n_inner_folds=CONFIG['n_inner_folds'],
                        lam_candidates=CONFIG['lam_candidates'])
                    for k in all_results[model_name]:
                        all_results[model_name][k].append(metrics[k])
                except Exception as e:
                    print(f"  ERROR [{model_name}] fold {fold_num}: {e}")

            elapsed = time.time() - start_time
            print(f"  Fold {fold_num}/{CONFIG['n_outer_folds'] * CONFIG['n_outer_repeats']} "
                  f"({elapsed:.0f}s)")

    # ---- Aggregate and print ----
    print(f"\n{'=' * 70}")
    print("RESULTS (mean ± std over nested CV folds)")
    print(f"{'=' * 70}")

    print(f"\n{'Model':<18s} {'QWK':>10s} {'Acc':>8s} {'MAE':>8s} "
          f"{'Macro-F1':>9s} {'BalAcc':>8s} {'NNZ':>6s}")
    print("-" * 75)

    for model_name in models_to_run:
        r = all_results[model_name]
        qwk_mean, qwk_std = np.mean(r['qwk']), np.std(r['qwk'])
        acc_mean = np.mean(r['acc'])
        mae_mean = np.mean(r['mae'])
        f1_mean = np.mean(r['macro_f1'])
        ba_mean = np.mean(r['bal_acc'])
        nnz_mean = np.mean(r['nnz']) if r['nnz'] else 0

        print(f"{model_name:<18s} {qwk_mean:.4f}±{qwk_std:.3f} "
              f"{acc_mean:.4f} {mae_mean:.4f} {f1_mean:.4f} {ba_mean:.4f} "
              f"{nnz_mean:.0f}")

    # Print per-class recall
    print(f"\n{'Model':<18s} {'Home':>8s} {'HomeHelp':>8s} {'SpecCare':>8s} "
          f"{'Hospice':>8s} {'Expired':>8s}")
    print("-" * 65)
    for model_name in models_to_run:
        recs = np.mean(all_results[model_name]['per_class_recall'], axis=0)
        print(f"{model_name:<18s} {recs[0]:8.3f} {recs[1]:8.3f} "
              f"{recs[2]:8.3f} {recs[3]:8.3f} {recs[4]:8.3f}")

    # ---- Save results ----
    os.makedirs(CONFIG['output_dir'], exist_ok=True)
    output_file = os.path.join(CONFIG['output_dir'], 'main_cv_results.json')
    # Convert numpy arrays for JSON
    serializable = {}
    for m in models_to_run:
        serializable[m] = {
            k: (v.tolist() if isinstance(v, np.ndarray) else v)
            for k, v in all_results[m].items()
        }
    with open(output_file, 'w') as f:
        json.dump(serializable, f, indent=2)
    print(f"\nResults saved to {output_file}")

    return all_results


if __name__ == '__main__':
    main()
