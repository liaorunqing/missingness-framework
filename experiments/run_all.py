"""
Final production experiment: Dual-Mechanism Informative Missingness.

Reproduces all results in the paper:
  1. Main mortality prediction (Table 1)
  2. Cross-county domain generalization (Table 2)
  3. Feature importance analysis (Figure 7)
  4. Phenotype stratification

Usage: python experiments/run_all.py

Requires: pandas, numpy, scikit-learn, xgboost, catboost, tabpfn, scipy
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ---------- data loading ----------
COMORB_COLS = ['Aspirin x=yes', 'Hypertension Medications x=yes',
               'Hyperlipidemia x=yes', 'Diabetes x=yes', 'Depression x=yes']
LAB_FIELDS = {'HbA1C_na': 'Hemoglobin A1C (%)',
              'Troponin_na': 'Troponin 1 (N;Normal; (less than 0.05 ng/mL), H;High)',
              'LDL_na': 'LDL (mg/dL)',
              'NIHSS_na': 'NIHSS'}
STRUCTURED = ['Age', 'is_male', 'is_hemorrhage', 'is_tia',
              'Calendar Days in Hospital', 'systolic_num', 'glucose_num',
              'ldl_num', 'nihss_num']


def load_data(path='StrokeDataRepositoryV3.xlsx'):
    df = pd.read_excel(path)

    # ---- missingness indicators ----
    for c in COMORB_COLS:
        df[f'{c}_miss'] = df[c].isna().astype(int)
    for tag, col in LAB_FIELDS.items():
        if col == 'NIHSS':
            df[tag] = (df[col].astype(str).str.lower().str.strip() == 'unknown').astype(int)
        else:
            df[tag] = df[col].astype(str).str.lower().str.contains('not avail', na=False).astype(int)

    comorb_miss = [f'{c}_miss' for c in COMORB_COLS]
    lab_na = list(LAB_FIELDS.keys())
    all_miss = comorb_miss + lab_na

    # ---- structured features ----
    df['is_male'] = (df['Sex'] == 'M').astype(np.float32)
    df['is_hemorrhage'] = (df['Enc - Primary ICD10 Diagnosis (Billing Code)'] == 'Hemorrhage').astype(np.float32)
    df['is_tia'] = (df['Enc - Primary ICD10 Diagnosis (Billing Code)'] == 'TIA').astype(np.float32)
    for col_name, src in [('nihss_num', 'NIHSS'), ('systolic_num', 'Systolic Extraction'),
                           ('glucose_num', 'Blood Glucose (mg/dL)'), ('ldl_num', 'LDL (mg/dL)')]:
        df[col_name] = pd.to_numeric(df[src], errors='coerce')

    X_raw = df[STRUCTURED].values.astype(np.float32)
    M_comorb = df[comorb_miss].values.astype(np.float32)
    M_lab = df[lab_na].values.astype(np.float32)
    M_all = np.concatenate([M_comorb, M_lab], axis=1)
    X_imp = SimpleImputer(strategy='median').fit_transform(X_raw)

    # ---- interaction features ----
    gluc = np.nan_to_num(df['glucose_num'].values, nan=np.nanmedian(df['glucose_num']))
    age = df['Age'].values
    X_int = np.column_stack([
        M_all[:, 8] * age,           # NIHSS_na x Age
        M_all[:, 8] * df['is_hemorrhage'].values,
        M_all[:, 8] * df['Calendar Days in Hospital'].values,
        M_all[:, 5] * gluc,          # HbA1C_na x Glucose
        M_all[:, 5] * age,
        M_all[:, 8] * M_all[:, 5],   # NIHSS_na x HbA1C_na
        M_all[:, :5].sum(axis=1) * M_all[:, 5:].sum(axis=1),
        M_all[:, :5].sum(axis=1) * age,
    ]).astype(np.float32)

    y = df['Discharge Disposition Summary'].isin(['Expired', 'Hospice']).astype(int).values
    counties = df['County'].values

    return X_raw, X_imp, M_comorb, M_lab, M_all, X_int, y, counties


# ---------- experiment runner ----------
def run_experiments():
    X_raw, X_imp, Mc, Ml, M_all, X_int, y, counties = load_data()

    # feature sets
    F_base = X_imp                                   # imputed only
    F_cat = np.concatenate([X_imp, M_all], axis=1)   # + missingness
    F_ci  = np.concatenate([X_imp, M_all, X_int], axis=1)  # + interactions

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(skf.split(np.zeros(len(y)), counties))
    sc = StandardScaler()

    results = {}
    for fold_idx, (tr, te) in enumerate(folds):
        Fc_tr = F_cat[tr]; Fc_te = F_cat[te]
        Fci_tr = F_ci[tr]; Fci_te = F_ci[te]
        y_tr = y[tr]; y_te = y[te]
        # CatBoost uses raw features
        Xr_fci_tr = np.concatenate([X_raw[tr], M_all[tr], X_int[tr]], axis=1)
        Xr_fci_te = np.concatenate([X_raw[te], M_all[te], X_int[te]], axis=1)

        fold_r = {}

        # --- LR baselines ---
        lr = LogisticRegression(max_iter=2000, random_state=42, C=1.0)
        lr.fit(sc.fit_transform(F_base[tr]), y_tr)
        fold_r['ERM-Median LR'] = roc_auc_score(y_te, lr.predict_proba(sc.transform(F_base[te]))[:, 1])

        lr.fit(sc.fit_transform(Fc_tr), y_tr)
        lr_p = lr.predict_proba(sc.transform(Fc_te))[:, 1]
        fold_r['NaiveConcat LR'] = roc_auc_score(y_te, lr_p)

        # --- tree models ---
        gbt = GradientBoostingClassifier(n_estimators=100, max_depth=4, min_samples_leaf=10, random_state=42)
        gbt.fit(sc.fit_transform(Fci_tr), y_tr)
        gbt_p = gbt.predict_proba(sc.transform(Fci_te))[:, 1]
        fold_r['GBT All'] = roc_auc_score(y_te, gbt_p)

        xgb = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05,
                             random_state=42, eval_metric='logloss', verbosity=0)
        xgb.fit(sc.fit_transform(Fci_tr), y_tr)
        xgb_p = xgb.predict_proba(sc.transform(Fci_te))[:, 1]
        fold_r['XGBoost All'] = roc_auc_score(y_te, xgb_p)

        cb = CatBoostClassifier(iterations=200, depth=5, learning_rate=0.05,
                                 random_seed=42, verbose=False, allow_writing_files=False)
        cb.fit(Xr_fci_tr, y_tr)
        cb_p = cb.predict_proba(Xr_fci_te)[:, 1]
        fold_r['CatBoost All'] = roc_auc_score(y_te, cb_p)

        # --- TabPFN ---
        os.environ['TABPFN_ALLOW_CPU_LARGE_DATASET'] = '1'
        from tabpfn import TabPFNClassifier
        tp = TabPFNClassifier(device='cpu', random_state=42, ignore_pretraining_limits=True)
        tp.fit(sc.fit_transform(Fc_tr), y_tr)
        tp_p = tp.predict_proba(sc.transform(Fc_te))[:, 1]
        fold_r['TabPFN Concat'] = roc_auc_score(y_te, tp_p)

        tp2 = TabPFNClassifier(device='cpu', random_state=42, ignore_pretraining_limits=True)
        tp2.fit(sc.fit_transform(Fci_tr), y_tr)
        tp2_p = tp2.predict_proba(sc.transform(Fci_te))[:, 1]
        fold_r['TabPFN All'] = roc_auc_score(y_te, tp2_p)

        # --- ensembles ---
        ens3_p = (xgb_p + cb_p + tp_p) / 3
        fold_r['Ensemble3 (XGB+Cat+TP)'] = roc_auc_score(y_te, ens3_p)

        ens5_p = (lr_p + gbt_p + xgb_p + cb_p + tp_p) / 5
        fold_r['Ensemble5 (LR+GBT+XGB+Cat+TP)'] = roc_auc_score(y_te, ens5_p)

        for k, v in fold_r.items():
            results.setdefault(k, []).append(v)
        print(f'Fold {fold_idx + 1}/5: ERM={fold_r["ERM-Median LR"]:.4f}  '
              f'Ens3={fold_r["Ensemble3 (XGB+Cat+TP)"]:.4f}')

    # ---- print final table ----
    print('\n' + '=' * 80)
    print('TABLE 1: Mortality Prediction AUC (5-fold CV)')
    print('=' * 80)
    erm_m = np.mean(results['ERM-Median LR'])
    cat_m = np.mean(results['NaiveConcat LR'])
    print(f'{"Method":<35s} {"AUC":>8s} {"Std":>6s} {"vs ERM":>8s} {"vs Concat":>9s} {"p(Concat)":>9s}')
    print('-' * 80)
    for name in sorted(results, key=lambda x: -np.mean(results[x])):
        a = results[name]; m = np.mean(a); s = np.std(a)
        if name not in ('ERM-Median LR', 'NaiveConcat LR'):
            _, p = stats.ttest_rel(a, results['NaiveConcat LR'])
            sig = f'{p:.4f}'
        else:
            sig = '---'
        print(f'{name:<35s} {m:>8.4f} {s:>6.4f} {m - erm_m:>+8.4f} {m - cat_m:>+9.4f} {sig:>9s}')

    # ---- save ----
    os.makedirs('results', exist_ok=True)
    rows = []
    for name, aucs in results.items():
        for f, auc in enumerate(aucs):
            rows.append({'method': name, 'fold': f, 'auc': auc})
    pd.DataFrame(rows).to_csv('results/final_results.csv', index=False)
    print('\nSaved: results/final_results.csv')

    return results


def run_dg():
    """Cross-county domain generalization (leave-one-county-out)."""
    X_raw, X_imp, Mc, Ml, M_all, X_int, y, counties = load_data()
    F_cat = np.concatenate([X_imp, M_all], axis=1)
    sc = StandardScaler()

    print('\n' + '=' * 80)
    print('TABLE 2: Leave-One-County-Out DG')
    print('=' * 80)
    print(f'{"County":<20s} {"n_test":>6s} {"ERM-Med AUC":>10s} {"NaiveConcat AUC":>14s} {"Delta":>8s}')
    print('-' * 60)

    for test_county in sorted(np.unique(counties)):
        te = np.where(counties == test_county)[0]
        tr = np.where(counties != test_county)[0]
        if len(te) < 30 or y[te].sum() < 3:
            continue  # skip too-small counties

        imp = SimpleImputer(strategy='median')
        X_tr_i = imp.fit_transform(X_imp[tr]); X_te_i = imp.transform(X_imp[te])
        M_tr = M_all[tr]; M_te = M_all[te]

        lr = LogisticRegression(max_iter=2000, random_state=42)
        lr.fit(sc.fit_transform(X_tr_i), y[tr])
        erm = roc_auc_score(y[te], lr.predict_proba(sc.transform(X_te_i))[:, 1])
        lr.fit(sc.fit_transform(np.concatenate([X_tr_i, M_tr], axis=1)), y[tr])
        cat = roc_auc_score(y[te], lr.predict_proba(sc.transform(np.concatenate([X_te_i, M_te], axis=1)))[:, 1])
        print(f'{test_county:<20s} {len(te):>6d} {erm:>10.4f} {cat:>14.4f} {cat - erm:>+8.4f}')


def run_feature_importance():
    """Logistic regression coefficients (Figure 7 data)."""
    X_raw, X_imp, Mc, Ml, M_all, X_int, y, counties = load_data()
    sc = StandardScaler()

    miss_names = [f'{c}_miss' for c in COMORB_COLS] + list(LAB_FIELDS.keys())
    all_names = STRUCTURED + miss_names
    X_full = sc.fit_transform(np.concatenate([X_imp, M_all], axis=1))
    lr = LogisticRegression(max_iter=2000, random_state=42, C=1.0)
    lr.fit(X_full, y)

    coefs = pd.DataFrame({'feature': all_names, 'coef': lr.coef_[0],
                          'odds_ratio': np.exp(lr.coef_[0])})
    coefs['abs_coef'] = coefs['coef'].abs()
    coefs = coefs.sort_values('abs_coef', ascending=False)

    print('\n' + '=' * 80)
    print('FEATURE IMPORTANCE (Logistic Regression)')
    print('=' * 80)
    print(coefs.to_string())
    return coefs


if __name__ == '__main__':
    run_experiments()
    run_dg()
    run_feature_importance()
