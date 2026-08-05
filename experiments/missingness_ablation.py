"""
Four-way feature ablation experiment.

Disentangles the contributions of:
  (A) Linear features only (no missingness indicators, no nonlinear)
  (B) Linear + missingness indicators
  (C) Linear + nonlinear expansions
  (D) Full: Linear + missingness + nonlinear

Also includes:
  - Median-imputation-only baseline
  - Median + unified indicators
  - Heterogeneous encoding (proposed)

Usage:
    python experiments/missingness_ablation.py
"""
import sys, os, json, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score

from src.preprocessing import load_raw_data, StrokePreprocessor, GROUP_B_NAMES
from src.dca_scad import DCA_SCAD
from src.metrics import (quadratic_weighted_kappa, mean_absolute_error,
                          cohens_d, hedges_g)

warnings.filterwarnings('ignore')

CONFIG = {
    'data_file': 'StrokeDataRepositoryV3.xlsx',
    'n_folds': 5,
    'n_repeats': 5,
    'random_state': 42,
    'output_dir': 'outputs/tables',
}

N_CLASSES = 5


def run_ablation_variant(raw_features, y, variant, pp_class):
    """Run 5x5-fold CV for a specific feature variant.

    variant: 'A' (linear only), 'B' (+missingness), 'C' (+nonlinear), 'D' (full)
    """
    all_metrics = {'acc': [], 'mae': [], 'qwk': [], 'macro_f1': [],
                   'bal_acc': [], 'nnz': []}
    n = len(y)

    for repeat in range(CONFIG['n_repeats']):
        cv = StratifiedKFold(n_splits=CONFIG['n_folds'], shuffle=True,
                             random_state=CONFIG['random_state'] + repeat * 100)
        for train_idx, test_idx in cv.split(np.zeros(n), y):
            # Subset raw features
            X_raw_train = {k: v[train_idx] for k, v in raw_features.items()}
            X_raw_test = {k: v[test_idx] for k, v in raw_features.items()}
            y_tr, y_te = y[train_idx], y[test_idx]

            # Preprocess inside fold
            pp = pp_class()
            pp.fit(X_raw_train)
            X_train = pp.transform(X_raw_train)
            X_test = pp.transform(X_raw_test)

            # Fit and evaluate
            m = DCA_SCAD(lam=0.01, gamma=3.7, max_outer=30, init='ridge')
            m.fit(X_train, y_tr)
            preds = m.predict(X_test)

            all_metrics['acc'].append(accuracy_score(y_te, preds))
            all_metrics['mae'].append(mean_absolute_error(y_te, preds))
            all_metrics['qwk'].append(quadratic_weighted_kappa(y_te, preds, N_CLASSES))
            all_metrics['macro_f1'].append(
                f1_score(y_te, preds, average='macro', zero_division=0))
            all_metrics['bal_acc'].append(balanced_accuracy_score(y_te, preds))
            all_metrics['nnz'].append(m.nnz)

    return all_metrics


# Custom preprocessors for each variant

class PreprocessorA(StrokePreprocessor):
    """Linear only — no missingness indicators, no nonlinear expansions."""
    def __init__(self):
        super().__init__(nonlinear=False)

    def _assemble(self, X_raw, age_vals):
        X = self._impute(X_raw)
        columns = []
        columns.append(X['Age'])
        columns.append(X['Sex_M'])
        for k in sorted(X.keys()):
            if k.startswith('Race_'):
                columns.append(X[k])
        for k in sorted(X.keys()):
            if k.startswith('Ins_'):
                columns.append(X[k])
        for k in sorted(X.keys()):
            if k.startswith('County_'):
                columns.append(X[k])
        columns.append(X['Underserved'])
        columns.append(X['First_visit'])
        from src.preprocessing import GROUP_A_NAMES
        for name in GROUP_A_NAMES:
            columns.append(X[name])
        columns.append(X['Prev_stroke'])
        # Smoking without missingness indicator
        smoke_nonmiss = X['Smoking'].copy()
        columns.append(smoke_nonmiss)
        # Group B values — WITHOUT missingness indicators
        for base in ['NIHSS', 'LKW_time', 'Under4_5h', 'Systolic', 'BP_category',
                      'Glucose', 'LDL', 'A1C', 'Troponin']:
            columns.append(X[base])
        columns.append(X['Drug_panel_pos'])
        # NO nonlinear, NO missingness indicators
        return np.column_stack(columns).astype(float)


class PreprocessorB(StrokePreprocessor):
    """Linear + missingness indicators — no nonlinear."""
    def __init__(self):
        super().__init__(nonlinear=False)
    # Inherits full _assemble from StrokePreprocessor but nonlinear=False


class PreprocessorC(StrokePreprocessor):
    """Linear + nonlinear — no missingness indicators."""
    def __init__(self):
        super().__init__(nonlinear=True)

    def _assemble(self, X_raw, age_vals):
        X = self._impute(X_raw)
        columns = []
        columns.append(X['Age'])
        columns.append(X['Sex_M'])
        for k in sorted(X.keys()):
            if k.startswith('Race_'):
                columns.append(X[k])
        for k in sorted(X.keys()):
            if k.startswith('Ins_'):
                columns.append(X[k])
        for k in sorted(X.keys()):
            if k.startswith('County_'):
                columns.append(X[k])
        columns.append(X['Underserved'])
        columns.append(X['First_visit'])
        from src.preprocessing import GROUP_A_NAMES
        for name in GROUP_A_NAMES:
            columns.append(X[name])
        columns.append(X['Prev_stroke'])
        columns.append(X['Smoking'])
        for base in ['NIHSS', 'LKW_time', 'Under4_5h', 'Systolic', 'BP_category',
                      'Glucose', 'LDL', 'A1C', 'Troponin']:
            columns.append(X[base])
        columns.append(X['Drug_panel_pos'])
        # Nonlinear
        nihss_imputed = X['NIHSS']
        columns.append(np.log1p(nihss_imputed))
        columns.append(nihss_imputed * age_vals)
        spline_feat = self.spline_.transform(age_vals.reshape(-1, 1))
        for j in range(spline_feat.shape[1]):
            columns.append(spline_feat[:, j])
        # NO missingness indicators
        return np.column_stack(columns).astype(float)


class PreprocessorD(StrokePreprocessor):
    """Full model: linear + missingness + nonlinear."""
    def __init__(self):
        super().__init__(nonlinear=True)
    # Inherits full _assemble


# ===========================================================================
# Main
# ===========================================================================

def main():
    print("=" * 70)
    print("FOUR-WAY FEATURE ABLATION")
    print("=" * 70)

    raw_features, y, _ = load_raw_data(CONFIG['data_file'])
    print(f"\nOutcome: {np.bincount(y)}")

    variants = [
        ('A: Linear only', PreprocessorA),
        ('B: +Missingness indicators', PreprocessorB),
        ('C: +Nonlinear', PreprocessorC),
        ('D: Full (both)', PreprocessorD),
    ]

    all_variant_results = {}
    for label, pp_class in variants:
        print(f"\nRunning variant: {label} ...")
        metrics = run_ablation_variant(raw_features, y, label, pp_class)
        all_variant_results[label] = metrics

    # ---- Print comparison table ----
    print(f"\n{'=' * 70}")
    print("ABLATION RESULTS")
    print(f"{'=' * 70}")
    print(f"\n{'Variant':<30s} {'QWK':>10s} {'Acc':>8s} {'MAE':>8s} "
          f"{'Macro-F1':>9s} {'BalAcc':>8s} {'NNZ':>6s}")
    print("-" * 85)

    for label, _ in variants:
        r = all_variant_results[label]
        print(f"{label:<30s} {np.mean(r['qwk']):.4f}±{np.std(r['qwk']):.3f} "
              f"{np.mean(r['acc']):.4f} {np.mean(r['mae']):.4f} "
              f"{np.mean(r['macro_f1']):.4f} {np.mean(r['bal_acc']):.4f} "
              f"{np.mean(r['nnz']):.0f}")

    # ---- Delta analysis ----
    print(f"\n{'=' * 70}")
    print("CONTRIBUTION ANALYSIS")
    print(f"{'=' * 70}")
    print(f"  Missingness contribution (B - A): "
          f"QWK Δ = {np.mean(all_variant_results['B: +Missingness indicators']['qwk']) - np.mean(all_variant_results['A: Linear only']['qwk']):+.4f}")
    print(f"  Nonlinear contribution (C - A):    "
          f"QWK Δ = {np.mean(all_variant_results['C: +Nonlinear']['qwk']) - np.mean(all_variant_results['A: Linear only']['qwk']):+.4f}")
    print(f"  Combined contribution (D - A):      "
          f"QWK Δ = {np.mean(all_variant_results['D: Full (both)']['qwk']) - np.mean(all_variant_results['A: Linear only']['qwk']):+.4f}")

    # Effect sizes
    d_miss = cohens_d(all_variant_results['D: Full (both)']['qwk'],
                      all_variant_results['C: +Nonlinear']['qwk'])
    d_nonlin = cohens_d(all_variant_results['D: Full (both)']['qwk'],
                         all_variant_results['B: +Missingness indicators']['qwk'])
    print(f"\n  Missingness effect (D vs C): Cohen's d = {d_miss:.3f}")
    print(f"  Nonlinear effect (D vs B):   Cohen's d = {d_nonlin:.3f}")

    # Save
    os.makedirs(CONFIG['output_dir'], exist_ok=True)
    output_file = os.path.join(CONFIG['output_dir'], 'ablation_results.json')
    serializable = {}
    for label, metrics in all_variant_results.items():
        serializable[label] = {k: v for k, v in metrics.items()}
    with open(output_file, 'w') as f:
        json.dump(serializable, f, indent=2, default=lambda x: x.tolist() if hasattr(x, 'tolist') else float(x))
    print(f"\nResults saved to {output_file}")


if __name__ == '__main__':
    main()
