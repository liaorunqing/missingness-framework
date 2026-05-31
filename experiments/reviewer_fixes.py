"""
Address reviewer feedback:
1. Native NaN baselines (CatBoost/XGBoost without any imputation or indicators)
2. Per-method breakdown: imputed-only vs +indicators
3. Multiple comparison correction for DG
4. More rigorous independence testing (chi-square)
5. DCIM-Net diagnostic analysis
"""
import os
os.environ['TABPFN_ALLOW_CPU_LARGE_DATASET'] = '1'

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from scipy import stats
from statsmodels.stats.multitest import multipletests
import warnings
warnings.filterwarnings('ignore')

COMORB_COLS = ['Aspirin x=yes','Hypertension Medications x=yes','Hyperlipidemia x=yes','Diabetes x=yes','Depression x=yes']
LAB_FIELDS = {'HbA1C_na': 'Hemoglobin A1C (%)', 'Troponin_na': 'Troponin 1 (N;Normal; (less than 0.05 ng/mL), H;High)',
              'LDL_na': 'LDL (mg/dL)', 'NIHSS_na': 'NIHSS'}
STRUCTURED = ['Age','is_male','is_hemorrhage','is_tia','Calendar Days in Hospital',
              'systolic_num','glucose_num','ldl_num','nihss_num']

def load():
    df = pd.read_excel('StrokeDataRepositoryV3.xlsx')
    for c in COMORB_COLS:
        df[f'{c}_miss'] = df[c].isna().astype(int)
    for tag, col in LAB_FIELDS.items():
        if col == 'NIHSS':
            df[tag] = (df[col].astype(str).str.lower().str.strip()=='unknown').astype(int)
        else:
            df[tag] = df[col].astype(str).str.lower().str.contains('not avail',na=False).astype(int)
    df['is_male'] = (df['Sex']=='M').astype(np.float32)
    df['is_hemorrhage'] = (df['Enc - Primary ICD10 Diagnosis (Billing Code)']=='Hemorrhage').astype(np.float32)
    df['is_tia'] = (df['Enc - Primary ICD10 Diagnosis (Billing Code)']=='TIA').astype(np.float32)
    for cn, src in [('nihss_num','NIHSS'),('systolic_num','Systolic Extraction'),
                     ('glucose_num','Blood Glucose (mg/dL)'),('ldl_num','LDL (mg/dL)')]:
        df[cn] = pd.to_numeric(df[src],errors='coerce')
    comorb_miss = [f'{c}_miss' for c in COMORB_COLS]
    lab_na = list(LAB_FIELDS.keys())
    X_raw = df[STRUCTURED].values.astype(np.float32)
    M_all = np.concatenate([df[comorb_miss].values.astype(np.float32),
                             df[lab_na].values.astype(np.float32)], axis=1)
    # Interaction features
    gluc = np.nan_to_num(df['glucose_num'].values, nan=np.nanmedian(df['glucose_num']))
    age = df['Age'].values
    X_int = np.column_stack([
        M_all[:,8]*age, M_all[:,8]*df['is_hemorrhage'].values,
        M_all[:,8]*df['Calendar Days in Hospital'].values,
        M_all[:,5]*gluc, M_all[:,5]*age, M_all[:,8]*M_all[:,5],
        M_all[:,:5].sum(axis=1)*M_all[:,5:].sum(axis=1), M_all[:,:5].sum(axis=1)*age,
    ]).astype(np.float32)
    y = df['Discharge Disposition Summary'].isin(['Expired','Hospice']).astype(int).values
    counties = df['County'].values
    X_imp = SimpleImputer(strategy='median').fit_transform(X_raw)
    return X_raw, X_imp, M_all, X_int, y, counties, df


# ===================================================================
# FIX 1 & 2: Native NaN baselines + per-method indicator gain
# ===================================================================
def fix_native_baselines():
    X_raw, X_imp, M_all, X_int, y, counties, df = load()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(skf.split(np.zeros(len(y)), counties))
    sc = StandardScaler()

    print('='*80)
    print('FIX 1&2: Native NaN baselines + per-method indicator gain')
    print('='*80)

    # We compare for EACH model: imputed-only vs imputed+indicators
    # For CatBoost/XGBoost: also raw NaN (no imputation, no indicators)
    results = {}
    for fold_idx, (tr, te) in enumerate(folds):
        Xr_tr, Xr_te = X_raw[tr], X_raw[te]
        Xi_tr, Xi_te = X_imp[tr], X_imp[te]
        M_tr, M_te = M_all[tr], M_all[te]
        y_tr, y_te = y[tr], y[te]

        fold_r = {}

        # --- LR ---
        lr = LogisticRegression(max_iter=2000, random_state=42, C=1.0)
        lr.fit(sc.fit_transform(Xi_tr), y_tr)
        lr_base = roc_auc_score(y_te, lr.predict_proba(sc.transform(Xi_te))[:,1])
        lr.fit(sc.fit_transform(np.concatenate([Xi_tr, M_tr], axis=1)), y_tr)
        lr_ind = roc_auc_score(y_te, lr.predict_proba(sc.transform(np.concatenate([Xi_te, M_te], axis=1)))[:,1])
        fold_r['LR imputed'] = lr_base
        fold_r['LR +indicators'] = lr_ind
        fold_r['LR delta'] = lr_ind - lr_base

        # --- GBT ---
        gbt = GradientBoostingClassifier(n_estimators=100, max_depth=4, min_samples_leaf=10, random_state=42)
        gbt.fit(sc.fit_transform(Xi_tr), y_tr)
        gbt_base = roc_auc_score(y_te, gbt.predict_proba(sc.transform(Xi_te))[:,1])
        gbt.fit(sc.fit_transform(np.concatenate([Xi_tr, M_tr], axis=1)), y_tr)
        gbt_ind = roc_auc_score(y_te, gbt.predict_proba(sc.transform(np.concatenate([Xi_te, M_te], axis=1)))[:,1])
        fold_r['GBT imputed'] = gbt_base
        fold_r['GBT +indicators'] = gbt_ind
        fold_r['GBT delta'] = gbt_ind - gbt_base

        # --- XGBoost: 3 variants ---
        # 1) imputed only
        xgb = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05,
                             random_state=42, eval_metric='logloss', verbosity=0)
        xgb.fit(sc.fit_transform(Xi_tr), y_tr)
        xgb_imp = roc_auc_score(y_te, xgb.predict_proba(sc.transform(Xi_te))[:,1])
        fold_r['XGB imputed'] = xgb_imp

        # 2) imputed + indicators
        xgb.fit(sc.fit_transform(np.concatenate([Xi_tr, M_tr], axis=1)), y_tr)
        xgb_ind = roc_auc_score(y_te, xgb.predict_proba(sc.transform(np.concatenate([Xi_te, M_te], axis=1)))[:,1])
        fold_r['XGB +indicators'] = xgb_ind
        fold_r['XGB delta'] = xgb_ind - xgb_imp

        # 3) RAW NaN (native handling, no imputation, no indicators)
        xgb.fit(Xr_tr, y_tr)
        xgb_raw = roc_auc_score(y_te, xgb.predict_proba(Xr_te)[:,1])
        fold_r['XGB raw NaN'] = xgb_raw

        # --- CatBoost: 3 variants ---
        cb = CatBoostClassifier(iterations=200, depth=5, learning_rate=0.05,
                                 random_seed=42, verbose=False, allow_writing_files=False)
        # 1) imputed only
        cb.fit(Xi_tr, y_tr)
        cb_imp = roc_auc_score(y_te, cb.predict_proba(Xi_te)[:,1])
        fold_r['CatBoost imputed'] = cb_imp

        # 2) imputed + indicators
        cb.fit(np.concatenate([Xi_tr, M_tr], axis=1), y_tr)
        cb_ind = roc_auc_score(y_te, cb.predict_proba(np.concatenate([Xi_te, M_te], axis=1))[:,1])
        fold_r['CatBoost +indicators'] = cb_ind
        fold_r['CatBoost delta'] = cb_ind - cb_imp

        # 3) RAW NaN (native)
        cb.fit(Xr_tr, y_tr)
        cb_raw = roc_auc_score(y_te, cb.predict_proba(Xr_te)[:,1])
        fold_r['CatBoost raw NaN'] = cb_raw

        for k, v in fold_r.items():
            results.setdefault(k, []).append(v)

    # Print summary
    print('\nPer-method indicator gain (imputed+indicators vs imputed-only):')
    print(f'  {"Model":<20s} {"Imputed":>8s} {"+Indicators":>12s} {"Delta":>8s} {"p-value":>8s}')
    print('  ' + '-'*60)
    for model in ['LR', 'GBT', 'XGB', 'CatBoost']:
        base_k = f'{model} imputed'; ind_k = f'{model} +indicators'
        if base_k in results and ind_k in results:
            b = np.mean(results[base_k]); i = np.mean(results[ind_k])
            d = i - b
            _, p = stats.ttest_rel(results[ind_k], results[base_k])
            print(f'  {model:<20s} {b:>8.4f} {i:>12.4f} {d:>+8.4f} {p:>8.4f}')

    print('\nRaw NaN (native missing handling, no imputation, no indicators):')
    for model, key in [('CatBoost', 'CatBoost raw NaN'), ('XGBoost', 'XGB raw NaN')]:
        if key in results:
            m = np.mean(results[key]); s = np.std(results[key])
            imp_key = f'{model} imputed'
            ind_key = f'{model} +indicators'
            imp_m = np.mean(results[imp_key]) if imp_key in results else 0
            ind_m = np.mean(results[ind_key]) if ind_key in results else 0
            print(f'  {model} raw NaN: AUC={m:.4f}+/-{s:.4f} (vs imputed={imp_m:.4f}, vs +ind={ind_m:.4f})')

    return results


# ===================================================================
# FIX 5: Multiple comparison correction for DG
# ===================================================================
def fix_dg_multiple_comparison():
    X_raw, X_imp, M_all, X_int, y, counties, df = load()
    sc = StandardScaler()

    print('\n' + '='*80)
    print('FIX 5: DG with multiple comparison correction')
    print('='*80)

    valid_counties = [c for c in np.unique(counties) if (counties==c).sum() >= 30 and y[counties==c].sum() >= 3]
    p_values = []
    deltas = []
    county_info = []

    for test_county in valid_counties:
        te = np.where(counties == test_county)[0]
        tr = np.where(counties != test_county)[0]
        n_test = len(te); n_mort = y[te].sum()

        imp = SimpleImputer(strategy='median')
        X_tr_i = imp.fit_transform(X_imp[tr]); X_te_i = imp.transform(X_imp[te])
        M_tr = M_all[tr]; M_te = M_all[te]

        # Bootstrap test
        np.random.seed(42)
        n_boot = 1000
        erm_b, cat_b = [], []
        for _ in range(n_boot):
            bidx = np.random.choice(len(tr), size=len(tr), replace=True)
            lr = LogisticRegression(max_iter=2000, random_state=42)
            lr.fit(sc.fit_transform(X_tr_i[bidx]), y[tr][bidx])
            erm_b.append(roc_auc_score(y[te], lr.predict_proba(sc.transform(X_te_i))[:,1]))
            lr.fit(sc.fit_transform(np.concatenate([X_tr_i[bidx], M_tr[bidx]], axis=1)), y[tr][bidx])
            cat_b.append(roc_auc_score(y[te], lr.predict_proba(sc.transform(np.concatenate([X_te_i, M_te], axis=1)))[:,1]))

        delta_boot = np.array(cat_b) - np.array(erm_b)
        # One-sided p: proportion of bootstrap deltas <= 0
        p_one_sided = (delta_boot <= 0).mean()

        p_values.append(p_one_sided)
        deltas.append(np.mean(delta_boot))
        county_info.append((test_county, n_test, n_mort, np.mean(erm_b), np.mean(cat_b), np.mean(delta_boot)))

    # Multiple comparison correction
    reject, p_corrected, _, _ = multipletests(p_values, method='fdr_bh')

    print(f'  {"County":<15s} {"n":>5s} {"n_mort":>7s} {"ERM":>8s} {"Concat":>8s} {"Delta":>8s} {"p_raw":>7s} {"p_fdr":>7s}')
    print('  ' + '-'*80)
    for (c, n, nm, erm, cat, d), p_raw, p_fdr, rej in zip(county_info, p_values, p_corrected, reject):
        sig = ' **' if p_fdr < 0.05 else (' *' if p_fdr < 0.10 else '')
        print(f'  {c:<15s} {n:>5d} {nm:>7d} {erm:>8.4f} {cat:>8.4f} {d:>+8.4f} {p_raw:>7.4f} {p_fdr:>7.4f}{sig}')

    return county_info, p_corrected


# ===================================================================
# FIX 6: More rigorous independence testing
# ===================================================================
def fix_independence_test():
    X_raw, X_imp, M_all, X_int, y, counties, df = load()
    comorb_miss = [f'{c}_miss' for c in COMORB_COLS]
    lab_na = list(LAB_FIELDS.keys())
    M_comorb = df[comorb_miss].values.astype(np.float32)
    M_lab = df[lab_na].values.astype(np.float32)

    print('\n' + '='*80)
    print('FIX 6: Rigorous independence testing')
    print('='*80)

    # 1. Chi-square test for each comorb-lab pair
    from scipy.stats import chi2_contingency
    print('\nPairwise chi-square independence tests (comorbidity x lab):')
    sig_count = 0; total_count = 0
    pair_results = []
    for i, cm in enumerate(comorb_miss):
        for j, lm in enumerate(lab_na):
            table = pd.crosstab(M_comorb[:, i].astype(int), M_lab[:, j].astype(int))
            chi2, p, dof, _ = chi2_contingency(table)
            total_count += 1
            if p < 0.05: sig_count += 1
            pair_results.append((cm, lm, chi2, p))

    # Report top 5 most dependent pairs
    pair_results.sort(key=lambda x: x[2], reverse=True)
    print(f'  Significant pairs (p<0.05): {sig_count}/{total_count}')
    print(f'  Top 5 most dependent pairs:')
    for cm, lm, chi2, p in pair_results[:5]:
        print(f'    {cm} x {lm}: chi2={chi2:.2f}, p={p:.4f}')

    # 2. Mutual information
    from sklearn.metrics import mutual_info_score
    mi_vals = []
    for i in range(5):
        for j in range(5, 9):
            mi = mutual_info_score(M_all[:, i].astype(int), M_all[:, j].astype(int))
            mi_vals.append(mi)
    print(f'\n  Mean MI (comorb-lab cross): {np.mean(mi_vals):.4f}')
    # Within-group MI
    mi_comorb = []
    for i in range(5):
        for j in range(i+1, 5):
            mi_comorb.append(mutual_info_score(M_all[:, i].astype(int), M_all[:, j].astype(int)))
    mi_lab = []
    for i in range(5, 9):
        for j in range(i+1, 9):
            mi_lab.append(mutual_info_score(M_all[:, i].astype(int), M_all[:, j].astype(int)))
    print(f'  Mean MI (comorb-comorb): {np.mean(mi_comorb):.4f}')
    print(f'  Mean MI (lab-lab): {np.mean(mi_lab):.4f}')
    print(f'  Ratio cross/within: {np.mean(mi_vals)/max(np.mean(mi_comorb), np.mean(mi_lab)):.4f}')

    # 3. Cramér's V for all pairs
    print('\n  Cramér V summary:')
    all_v = []
    for i in range(9):
        for j in range(i+1, 9):
            table = pd.crosstab(M_all[:, i].astype(int), M_all[:, j].astype(int))
            chi2, _, _, _ = chi2_contingency(table)
            n = table.sum().sum()
            v = np.sqrt(chi2 / (n * min(table.shape[0]-1, table.shape[1]-1)))
            all_v.append(v)
    cross_v = []
    for i in range(5):
        for j in range(5, 9):
            table = pd.crosstab(M_all[:, i].astype(int), M_all[:, j].astype(int))
            chi2, _, _, _ = chi2_contingency(table)
            n = table.sum().sum()
            v = np.sqrt(chi2 / (n * min(table.shape[0]-1, table.shape[1]-1)))
            cross_v.append(v)
    print(f'  Mean Cramér V (all pairs): {np.mean(all_v):.4f}')
    print(f'  Mean Cramér V (cross-group): {np.mean(cross_v):.4f}')
    print(f'  Max Cramér V (cross-group): {np.max(cross_v):.4f}')

    return pair_results


# ===================================================================
# FIX 3: DCIM-Net diagnostic
# ===================================================================
def fix_dcim_diagnostic():
    X_raw, X_imp, M_all, X_int, y, counties, df = load()
    M_comorb = df[[f'{c}_miss' for c in COMORB_COLS]].values.astype(np.float32)
    M_lab = df[list(LAB_FIELDS.keys())].values.astype(np.float32)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(skf.split(np.zeros(len(y)), counties))
    sc = StandardScaler()

    print('\n' + '='*80)
    print('FIX 3: DCIM-Net diagnostic analysis')
    print('='*80)

    # Test: does DCIM-Net overfit? Compare train vs test AUC
    from dcim_net import DCIMNet, train_dcim_net, evaluate_dcim_net

    train_aucs, test_aucs, n_params = [], [], 0
    for fold_idx, (tr, te) in enumerate(folds[:2]):  # Just 2 folds for diagnostic
        Xi_tr, Xi_te = X_imp[tr], X_imp[te]
        Mc_tr, Mc_te = M_comorb[tr], M_comorb[te]
        Ml_tr, Ml_te = M_lab[tr], M_lab[te]
        y_tr, y_te = y[tr], y[te]

        Xi_tr_s = sc.fit_transform(Xi_tr); Xi_te_s = sc.transform(Xi_te)

        # Train/val split
        np.random.seed(42 + fold_idx)
        n_tr = len(Xi_tr_s)
        val_idx = np.random.choice(n_tr, size=int(0.2*n_tr), replace=False)
        tr_sub = np.array([i for i in range(n_tr) if i not in val_idx])

        # Dummy discharge labels
        yd_tr = y_tr.copy()

        model = DCIMNet(d_input=9, n_comorb=5, n_lab=4, d_embed=8, d_model=32, n_heads=4,
                        n_miss_layers=2, n_tasks=2, n_classes_task=[2, 2], dropout=0.1)
        n_params = sum(p.numel() for p in model.parameters())

        model, _ = train_dcim_net(
            model, Xi_tr_s[tr_sub], Mc_tr[tr_sub], Ml_tr[tr_sub],
            y_tr[tr_sub], yd_tr[tr_sub],
            Xi_tr_s[val_idx], Mc_tr[val_idx], Ml_tr[val_idx],
            y_tr[val_idx], yd_tr[val_idx],
            epochs=200, lambda_contrast=0.1, device='cpu', verbose=False
        )

        # Train AUC
        res_tr = evaluate_dcim_net(model, Xi_tr_s, Mc_tr, Ml_tr, y_tr, device='cpu')
        train_aucs.append(res_tr['auc'])
        # Test AUC
        res_te = evaluate_dcim_net(model, Xi_te_s, Mc_te, Ml_te, y_te, device='cpu')
        test_aucs.append(res_te['auc'])

    print(f'  DCIM-Net parameters: {n_params}')
    print(f'  Train AUC: {np.mean(train_aucs):.4f} (fold 1={train_aucs[0]:.4f}, fold 2={train_aucs[1]:.4f})')
    print(f'  Test AUC:  {np.mean(test_aucs):.4f} (fold 1={test_aucs[0]:.4f}, fold 2={test_aucs[1]:.4f})')
    print(f'  Overfitting gap: {np.mean(train_aucs) - np.mean(test_aucs):+.4f}')
    print(f'  Training samples per fold: ~{int(0.8*0.8*len(y))} (80% train * 80% sub-train)')
    print(f'  Ratio params/samples: {n_params}/{int(0.8*0.8*len(y))} = {n_params/(0.8*0.8*len(y)):.1f}')
    print(f'  Conclusion: model has ~{n_params/(0.8*0.8*len(y)):.0f}x more params than training samples -> severe overfitting risk')


# ===================================================================
# FIX 7: SHAP interaction analysis
# ===================================================================
def fix_shap_analysis():
    X_raw, X_imp, M_all, X_int, y, counties, df = load()
    sc = StandardScaler()

    print('\n' + '='*80)
    print('FIX 7: SHAP interaction analysis')
    print('='*80)

    # Train XGBoost on full data (for SHAP analysis)
    X_full = np.concatenate([X_imp, M_all], axis=1)
    miss_names = [f'{c}_miss' for c in COMORB_COLS] + list(LAB_FIELDS.keys())
    all_names = STRUCTURED + miss_names

    X_full_s = sc.fit_transform(X_full)
    xgb = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05,
                         random_state=42, eval_metric='logloss', verbosity=0)
    xgb.fit(X_full_s, y)

    # SHAP
    import shap
    explainer = shap.TreeExplainer(xgb)
    shap_values = explainer.shap_values(X_full_s)

    # Top features by mean |SHAP|
    mean_shap = np.abs(shap_values).mean(axis=0)
    top_idx = np.argsort(mean_shap)[-15:][::-1]

    print('\n  Top 15 features by mean |SHAP|:')
    for i in top_idx:
        print(f'    {all_names[i]:<35s}: |SHAP|={mean_shap[i]:.4f}')

    # Interaction: HbA1C_na x glucose
    # Find indices
    hba1c_idx = all_names.index('HbA1C_na')
    glucose_idx = all_names.index('glucose_num')

    # SHAP interaction values
    shap_interaction = explainer.shap_interaction_values(X_full_s)

    # Mean interaction strength
    interaction_strength = np.abs(shap_interaction).mean(axis=0)

    # Top interactions involving missingness indicators
    miss_indices = [all_names.index(n) for n in miss_names]
    print('\n  Top interactions involving missingness indicators:')
    inter_pairs = []
    for mi in miss_indices:
        for j in range(len(all_names)):
            if mi != j:
                inter_pairs.append((all_names[mi], all_names[j], interaction_strength[mi, j]))
    inter_pairs.sort(key=lambda x: -x[2])
    for mi, fj, val in inter_pairs[:10]:
        print(f'    {mi} x {fj}: interaction={val:.4f}')

    # Specific example: glucose with vs without HbA1C
    print('\n  Clinical example: glucose x HbA1C_na interaction')
    # Find patients with HbA1C available vs not
    hba1c_avail = df['HbA1C_na'].values == 0
    hba1c_not = df['HbA1C_na'].values == 1
    print(f'    Patients with HbA1C available (n={hba1c_avail.sum()}): mean glucose SHAP = {shap_values[hba1c_avail, glucose_idx].mean():.4f}')
    print(f'    Patients with HbA1C NOT available (n={hba1c_not.sum()}): mean glucose SHAP = {shap_values[hba1c_not, glucose_idx].mean():.4f}')

    return shap_values, all_names


if __name__ == '__main__':
    fix_native_baselines()
    fix_dg_multiple_comparison()
    fix_independence_test()
    fix_dcim_diagnostic()
    fix_shap_analysis()
    print('\n' + '='*80)
    print('All reviewer fixes complete.')
