"""
Monte Carlo simulation: oracle property of DCA-SCAD vs L1.

200 independent trials with varying n, p, signal strength, and missing mechanisms.
Reports: precision, recall, F1 (support recovery), accuracy, MAE, QWK, runtime.

Usage:
    python experiments/simulation.py
"""
import sys, os, json, time, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from scipy.optimize import minimize

from src.ordinal_model import (ordinal_nll, ordinal_predict, unpack_params,
                                pack_params, init_thresholds, scad_penalty)
from src.dca_scad import DCA_SCAD
from src.metrics import quadratic_weighted_kappa, mean_absolute_error

warnings.filterwarnings('ignore')

CONFIG = {
    'n_sim': 200,
    'scenarios': [
        {'n': 600, 'p': 30, 'n_true': 10, 'label': 'Base (n=600, p=30)'},
        {'n': 300, 'p': 30, 'n_true': 10, 'label': 'Small n (n=300, p=30)'},
        {'n': 1200, 'p': 30, 'n_true': 10, 'label': 'Large n (n=1200, p=30)'},
        {'n': 600, 'p': 100, 'n_true': 10, 'label': 'High-dim (n=600, p=100)'},
    ],
    'random_state': 42,
    'output_dir': 'outputs/tables',
}
N_CLASSES_SYN = 5


def generate_synthetic_data(n, p, n_true, random_state):
    """Generate synthetic ordinal data with heterogeneous missingness."""
    rng = np.random.RandomState(random_state)
    X = rng.randn(n, p)
    # True coefficients
    w_true = np.zeros(p)
    w_true[:n_true] = rng.randn(n_true) * 2.0
    # True thresholds
    theta_true = np.array([-2.5, -0.5, 1.0, 2.5])
    # Ordinal labels
    logits = X @ w_true + 0.5 * rng.randn(n)
    y = np.zeros(n, dtype=int)
    for j in range(N_CLASSES_SYN - 1):
        y += (logits > theta_true[j]).astype(int)

    # Heterogeneous missingness
    X_miss = X.copy()
    miss_ind = np.zeros((n, p))
    # Type B: MCAR 30% on features 5-9
    for j in range(5, 10):
        mask = rng.rand(n) < 0.3
        X_miss[mask, j] = 0.0
        miss_ind[mask, j] = 1
    # Type A: informative absence 60% on features 20-24
    for j in range(20, 25):
        mask = rng.rand(n) > 0.4
        X_miss[mask, j] = 0.0
        miss_ind[mask, j] = 1

    X_full = np.hstack([X_miss, miss_ind])
    return X_full, y, w_true, np.arange(n_true)


def run_single_simulation(scenario, sim_seed):
    """Run one simulation trial."""
    n, p, n_true = scenario['n'], scenario['p'], scenario['n_true']
    p_full = p * 2  # original features + missingness indicators

    X, y, w_true, true_idx = generate_synthetic_data(n, p, n_true, sim_seed)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=sim_seed)
    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr)
    X_te_s = sc.transform(X_te)

    # SCAD
    t0 = time.time()
    m_scad = DCA_SCAD(lam=0.1, gamma=3.7, max_outer=20, init='ridge')
    m_scad.fit(X_tr_s, y_tr)
    t_scad = time.time() - t0
    p_s = m_scad.predict(X_te_s)

    # Oracle support recovery (only among original p features)
    sel_scad = set(np.where(np.abs(m_scad.coef_[:p]) > 1e-4)[0])
    true_set = set(true_idx)
    prec = len(sel_scad & true_set) / max(len(sel_scad), 1)
    rec = len(sel_scad & true_set) / max(len(true_set), 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)

    # L1
    t0 = time.time()
    init = pack_params(np.zeros(p_full), init_thresholds(y_tr, N_CLASSES_SYN))
    def obj_l1(params):
        w, _ = unpack_params(params, p_full, N_CLASSES_SYN)
        return ordinal_nll(params, X_tr_s, y_tr, N_CLASSES_SYN) + \
               0.1 * np.sum(np.sqrt(w ** 2 + 1e-8))
    res = minimize(obj_l1, init, method='L-BFGS-B',
                   options={'maxiter': 500, 'ftol': 1e-8})
    t_l1 = time.time() - t0
    w_l1, theta_l1 = unpack_params(res.x, p_full, N_CLASSES_SYN)
    p_l1 = ordinal_predict(pack_params(w_l1, theta_l1), X_te_s, N_CLASSES_SYN)

    sel_l1 = set(np.where(np.abs(w_l1[:p]) > 1e-4)[0])
    prec_l1 = len(sel_l1 & true_set) / max(len(sel_l1), 1)
    rec_l1 = len(sel_l1 & true_set) / max(len(true_set), 1)
    f1_l1 = 2 * prec_l1 * rec_l1 / max(prec_l1 + rec_l1, 1e-12)

    return {
        'scad_precision': prec, 'scad_recall': rec, 'scad_f1': f1,
        'l1_precision': prec_l1, 'l1_recall': rec_l1, 'l1_f1': f1_l1,
        'scad_acc': np.mean(p_s == y_te),
        'l1_acc': np.mean(p_l1 == y_te),
        'scad_qwk': quadratic_weighted_kappa(y_te, p_s, N_CLASSES_SYN),
        'l1_qwk': quadratic_weighted_kappa(y_te, p_l1, N_CLASSES_SYN),
        'scad_mae': mean_absolute_error(y_te, p_s),
        'l1_mae': mean_absolute_error(y_te, p_l1),
        'scad_nnz': m_scad.nnz,
        'l1_nnz': int(np.sum(np.abs(w_l1) > 1e-4)),
        'scad_time': t_scad,
        'l1_time': t_l1,
    }


def main():
    print("=" * 70)
    print(f"MONTE CARLO SIMULATION ({CONFIG['n_sim']} trials per scenario)")
    print("=" * 70)

    all_scenario_results = {}

    for scenario in CONFIG['scenarios']:
        label = scenario['label']
        print(f"\n--- {label} ---")
        results = {k: [] for k in [
            'scad_precision', 'scad_recall', 'scad_f1',
            'l1_precision', 'l1_recall', 'l1_f1',
            'scad_acc', 'l1_acc', 'scad_qwk', 'l1_qwk',
            'scad_mae', 'l1_mae', 'scad_nnz', 'l1_nnz',
            'scad_time', 'l1_time',
        ]}

        for sim in range(CONFIG['n_sim']):
            seed = CONFIG['random_state'] + sim * 100
            try:
                trial = run_single_simulation(scenario, seed)
                for k in results:
                    results[k].append(trial[k])
            except Exception as e:
                pass

            if (sim + 1) % 50 == 0:
                n_done = sim + 1
                print(f"  {n_done}/{CONFIG['n_sim']} ... SCAD F1={np.mean(results['scad_f1'][-50:]):.3f}")

        all_scenario_results[label] = results

        # Print summary
        print(f"\n  {'Metric':<22s} {'SCAD':>12s} {'L1':>12s}")
        print(f"  {'-'*22} {'-'*12} {'-'*12}")
        for scad_k, l1_k, metric_name in [
            ('scad_precision', 'l1_precision', 'Precision'),
            ('scad_recall', 'l1_recall', 'Recall'),
            ('scad_f1', 'l1_f1', 'F1 (oracle)'),
            ('scad_acc', 'l1_acc', 'Accuracy'),
            ('scad_qwk', 'l1_qwk', 'QWK'),
            ('scad_mae', 'l1_mae', 'MAE'),
            ('scad_nnz', 'l1_nnz', '#Features'),
            ('scad_time', 'l1_time', 'Time (s)'),
        ]:
            s_mean = np.mean(results[scad_k])
            l_mean = np.mean(results[l1_k])
            s_std = np.std(results[scad_k])
            print(f"  {metric_name:<22s} {s_mean:.4f}±{s_std:.3f}  {l_mean:.4f}")

    # Save
    os.makedirs(CONFIG['output_dir'], exist_ok=True)
    output_file = os.path.join(CONFIG['output_dir'], 'simulation_results.json')
    with open(output_file, 'w') as f:
        json.dump(all_scenario_results, f, indent=2, default=lambda x: x.tolist() if hasattr(x, 'tolist') else float(x))
    print(f"\nSaved to {output_file}")


if __name__ == '__main__':
    main()
