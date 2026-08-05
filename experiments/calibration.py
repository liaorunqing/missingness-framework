"""
Calibration analysis for ordinal stroke outcome prediction.

Reports:
- Ordinal Brier Score
- Per-class calibration curves
- Calibration intercept/slope
- Expected Calibration Error (ECE)

Usage:
    python experiments/calibration.py
"""
import sys, os, json, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from sklearn.model_selection import StratifiedKFold
from src.preprocessing import StrokePreprocessor, load_raw_data
from src.ordinal_model import ordinal_predict_proba, pack_params
from src.dca_scad import DCA_SCAD
from src.baselines import OrdinalL2
from src.metrics import (ordinal_brier_score, calibration_intercept_slope,
                          expected_calibration_error, quadratic_weighted_kappa)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

CONFIG = {
    'data_file': 'StrokeDataRepositoryV3.xlsx',
    'nonlinear': True,
    'n_folds': 5,
    'random_state': 42,
    'output_dir': 'outputs/figures',
}
N_CLASSES = 5
CLASS_NAMES = ['Home', 'HomeHelp', 'SpecCare', 'Hospice', 'Expired']


def main():
    print("=" * 70)
    print("CALIBRATION ANALYSIS")
    print("=" * 70)

    raw_features, y, _ = load_raw_data(CONFIG['data_file'])
    n = len(y)

    # Collect out-of-fold probabilities
    all_y_true = []
    all_y_prob_scad = np.zeros((n, N_CLASSES))
    all_y_prob_l2 = np.zeros((n, N_CLASSES))
    all_y_pred_scad = np.zeros(n, dtype=int)
    all_y_pred_l2 = np.zeros(n, dtype=int)

    cv = StratifiedKFold(n_splits=CONFIG['n_folds'], shuffle=True,
                         random_state=CONFIG['random_state'])

    for train_idx, test_idx in cv.split(np.zeros(n), y):
        Xr_tr = {k: v[train_idx] for k, v in raw_features.items() if isinstance(v, np.ndarray)}
        Xr_te = {k: v[test_idx] for k, v in raw_features.items() if isinstance(v, np.ndarray)}
        y_tr, y_te = y[train_idx], y[test_idx]

        # Preprocess
        pp = StrokePreprocessor(nonlinear=CONFIG['nonlinear'])
        pp.fit(Xr_tr)
        X_train = pp.transform(Xr_tr)
        X_test = pp.transform(Xr_te)

        # DCA-SCAD
        m_scad = DCA_SCAD(lam=0.01, gamma=3.7, max_outer=30, init='ridge')
        m_scad.fit(X_train, y_tr)
        params_scad = pack_params(m_scad.coef_, m_scad.thresholds_)
        proba_scad = ordinal_predict_proba(params_scad, X_test, N_CLASSES)
        all_y_prob_scad[test_idx] = proba_scad
        all_y_pred_scad[test_idx] = m_scad.predict(X_test)

        # Ordinal-L2 (reference)
        m_l2 = OrdinalL2(alpha=0.01)
        m_l2.fit(X_train, y_tr)
        params_l2 = pack_params(m_l2.coef_, m_l2.thresholds_)
        proba_l2 = ordinal_predict_proba(params_l2, X_test, N_CLASSES)
        all_y_prob_l2[test_idx] = proba_l2
        all_y_pred_l2[test_idx] = m_l2.predict(X_test)

    all_y_true = y

    # ---- Metrics ----
    print(f"\n{'Metric':<30s} {'DCA-SCAD':>12s} {'Ordinal-L2':>12s}")
    print("-" * 56)

    brier_scad = ordinal_brier_score(all_y_true, all_y_prob_scad, N_CLASSES)
    brier_l2 = ordinal_brier_score(all_y_true, all_y_prob_l2, N_CLASSES)
    print(f"{'Ordinal Brier Score':<30s} {brier_scad:12.4f} {brier_l2:12.4f}")

    ece_scad = expected_calibration_error(all_y_true, all_y_prob_scad)
    ece_l2 = expected_calibration_error(all_y_true, all_y_prob_l2)
    print(f"{'ECE (10 bins)':<30s} {ece_scad:12.4f} {ece_l2:12.4f}")

    qwk_scad = quadratic_weighted_kappa(all_y_true, all_y_pred_scad, N_CLASSES)
    qwk_l2 = quadratic_weighted_kappa(all_y_true, all_y_pred_l2, N_CLASSES)
    print(f"{'QWK':<30s} {qwk_scad:12.4f} {qwk_l2:12.4f}")

    # Per-class calibration
    int_scad, slp_scad = calibration_intercept_slope(all_y_true, all_y_prob_scad, N_CLASSES)
    int_l2, slp_l2 = calibration_intercept_slope(all_y_true, all_y_prob_l2, N_CLASSES)
    print(f"\n{'Per-class Calibration':}")
    print(f"{'Class':<12s} {'SCAD Int':>10s} {'SCAD Slope':>10s} "
          f"{'L2 Int':>10s} {'L2 Slope':>10s}")
    for c in range(N_CLASSES):
        print(f"{CLASS_NAMES[c]:<12s} {int_scad[c]:10.4f} {slp_scad[c]:10.4f} "
              f"{int_l2[c]:10.4f} {slp_l2[c]:10.4f}")

    # ---- Calibration plot ----
    os.makedirs(CONFIG['output_dir'], exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, (name, proba) in zip(axes, [('DCA-SCAD', all_y_prob_scad),
                                         ('Ordinal-L2', all_y_prob_l2)]):
        for c in range(N_CLASSES):
            # Bin by predicted probability and compute observed frequency
            p_c = proba[:, c]
            order = np.argsort(p_c)
            p_sorted = p_c[order]
            y_sorted = (all_y_true[order] == c).astype(float)
            # Rolling window smoothing
            window = max(len(y) // 20, 10)
            obs = np.convolve(y_sorted, np.ones(window) / window, mode='valid')
            pred = np.convolve(p_sorted, np.ones(window) / window, mode='valid')
            ax.plot(pred, obs, alpha=0.6, linewidth=1, label=f'{CLASS_NAMES[c]}')

        ax.plot([0, 1], [0, 1], 'k--', linewidth=0.8, label='Perfect')
        ax.set_xlabel('Predicted Probability')
        ax.set_ylabel('Observed Frequency')
        ax.set_title(f'{name}')
        ax.legend(fontsize=7, loc='upper left')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

    plt.suptitle('Calibration Curves — Stroke Outcome Prediction', fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(CONFIG['output_dir'], 'calibration_curves.pdf'),
                dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\nCalibration plot saved to {CONFIG['output_dir']}/calibration_curves.pdf")


if __name__ == '__main__':
    main()
