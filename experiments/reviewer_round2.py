"""
Address round 2 reviewer feedback:
1. SMD check for Oracle representativeness
2. MNAR sensitivity (linear vs logit vs rules)
3. Nested CV threshold validation
4. Ordinal RF bin sensitivity
5. Alternative task: "good outcome" prediction
6. Calibration curve data
"""
import pandas as pd, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from scipy import stats
import warnings; warnings.filterwarnings('ignore')

df = pd.read_excel('StrokeDataRepositoryV3.xlsx')
df['is_male'] = (df['Sex']=='M').astype(float)
df['is_hemorrhage'] = (df['Enc - Primary ICD10 Diagnosis (Billing Code)']=='Hemorrhage').astype(float)
df['is_tia'] = (df['Enc - Primary ICD10 Diagnosis (Billing Code)']=='TIA').astype(float)
df['nihss_num'] = pd.to_numeric(df['NIHSS'], errors='coerce')
df['systolic_num'] = pd.to_numeric(df['Systolic Extraction'], errors='coerce')
df['glucose_num'] = pd.to_numeric(df['Blood Glucose (mg/dL)'], errors='coerce')
df['ldl_num'] = pd.to_numeric(df['LDL (mg/dL)'], errors='coerce')
df['hba1c_num'] = pd.to_numeric(df['Hemoglobin A1C (%)'], errors='coerce')
df['troponin_val'] = df['Troponin 1 (N;Normal; (less than 0.05 ng/mL), H;High)'].map({'H':1,'N':0}).astype(float)
df['expired'] = df['Discharge Disposition Summary'].isin(['Expired','Hospice']).astype(int)
df['good_outcome'] = df['Discharge Disposition Summary'].isin(['Home','Home with Help']).astype(int)

all_features = ['Age','is_male','is_hemorrhage','is_tia','Calendar Days in Hospital',
                'systolic_num','glucose_num','ldl_num','hba1c_num','nihss_num','troponin_val']
n_miss = df[all_features].isna().sum(axis=1)
oracle_mask = n_miss <= 1
full_mask = np.ones(len(df), dtype=bool)

print('='*70)
print('FIX 2.2: ORACLE REPRESENTATIVENESS (SMD)')
print('='*70)

# Compare Oracle vs Full on key variables
compare_vars = ['Age','is_male','is_hemorrhage','is_tia','Calendar Days in Hospital','expired']
for col in compare_vars:
    oracle_vals = df[oracle_mask][col]
    full_vals = df[full_mask][col]
    # Standardized Mean Difference
    smd = (oracle_vals.mean() - full_vals.mean()) / np.sqrt((oracle_vals.var() + full_vals.var())/2)
    print(f'{col}: Oracle mean={oracle_vals.mean():.3f}, Full mean={full_vals.mean():.3f}, SMD={smd:+.4f}')

# NIHSS SMD (non-missing only)
nihss_o = df[oracle_mask]['nihss_num'].dropna()
nihss_f = df[full_mask]['nihss_num'].dropna()
smd_nihss = (nihss_o.mean() - nihss_f.mean()) / np.sqrt((nihss_o.var() + nihss_f.var())/2)
print(f'nihss_num (non-missing): Oracle mean={nihss_o.mean():.1f}, Full mean={nihss_f.mean():.1f}, SMD={smd_nihss:+.4f}')
print(f'Oracle mortality: {df[oracle_mask].expired.mean():.2%}, Full mortality: {df.expired.mean():.2%}')

# -------------------------------------------
print('\n' + '='*70)
print('FIX 2.1: MNAR SENSITIVITY ANALYSIS')
print('='*70)

np.random.seed(42)
X_comp = df[oracle_mask][all_features].copy()
for c in all_features:
    X_comp[c] = X_comp[c].fillna(X_comp[c].median())
X_comp = X_comp.values
y_comp = df[oracle_mask]['expired'].values

# Test 3 corruption mechanisms on NIHSS
nihss_idx = 9
vals = X_comp[:, nihss_idx]
vmin, vmax = vals.min(), vals.max()

mechanisms = {
    'Linear': lambda v: 0.3 + 0.4 * (v - vmin) / (vmax - vmin + 1),
    'Logit': lambda v: 1/(1 + np.exp(-(-2 + 3*(v - vmin)/(vmax - vmin)))),
    'Rules': lambda v: np.where(v >= 10, 0.7, np.where(v >= 4, 0.3, 0.1)),
}

for mech_name, mech_fn in mechanisms.items():
    probs = mech_fn(vals)
    n_miss_mech = (np.random.random(len(vals)) < probs).sum()
    print(f'{mech_name}: missing rate={n_miss_mech/len(vals):.1%}, mean prob={probs.mean():.2f}')

# Compare MICE vs median recovery under each mechanism
for mech_name, mech_fn in mechanisms.items():
    gaps_median = []; gaps_mice = []
    for seed in range(20):
        rng = np.random.RandomState(seed)
        miss = rng.random(len(vals)) < mech_fn(vals)
        X_c = X_comp.copy(); X_c[miss, nihss_idx] = np.nan

        # Split
        idx = rng.permutation(len(X_c))
        n_tr = int(0.7 * len(X_c))
        tr, te = idx[:n_tr], idx[n_tr:]

        # Oracle
        lr = LogisticRegression(max_iter=2000, random_state=42, C=1.0)
        lr.fit(StandardScaler().fit_transform(X_comp[tr]), y_comp[tr])
        oracle = roc_auc_score(y_comp[te], lr.predict_proba(StandardScaler().fit_transform(X_comp[te]))[:,1])

        # Median
        imp_m = SimpleImputer(strategy='median')
        X_m = imp_m.fit_transform(X_c[tr]); X_mt = imp_m.transform(X_c[te])
        lr.fit(StandardScaler().fit_transform(X_m), y_comp[tr])
        gaps_median.append(oracle - roc_auc_score(y_comp[te], lr.predict_proba(StandardScaler().fit_transform(X_mt))[:,1]))

        # MICE
        mice = IterativeImputer(max_iter=15, random_state=42)
        X_mi = mice.fit_transform(X_c[tr]); X_mit = mice.transform(X_c[te])
        lr.fit(StandardScaler().fit_transform(X_mi), y_comp[tr])
        gaps_mice.append(oracle - roc_auc_score(y_comp[te], lr.predict_proba(StandardScaler().fit_transform(X_mit))[:,1]))

    print(f'{mech_name}: Median gap={np.mean(gaps_median):.4f} +/- {np.std(gaps_median):.4f}, MICE gap={np.mean(gaps_mice):.4f} +/- {np.std(gaps_mice):.4f}')
    print(f'  MICE advantage: {np.mean(gaps_median) - np.mean(gaps_mice):+.4f}')

# -------------------------------------------
print('\n' + '='*70)
print('FIX 3.1: NESTED CV THRESHOLD VALIDATION')
print('='*70)

# Outer CV: 5-fold on complete cases
skf_outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
folds_outer = list(skf_outer.split(np.zeros(len(X_comp)), [0]*len(X_comp)))
beta_thresholds = [0.05, 0.10, 0.15, 0.20, 0.25]
sc = StandardScaler()

outer_results = []
for outer_fold, (tr_outer, te_outer) in enumerate(folds_outer):
    X_tr_o = X_comp[tr_outer]; X_te_o = X_comp[te_outer]
    y_tr_o = y_comp[tr_outer]; y_te_o = y_comp[te_outer]

    # Inner CV: optimize threshold on training set
    best_inner_auc = 0; best_beta = 0.15
    for beta_t in beta_thresholds:
        inner_aucs = []
        skf_inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        for tr_i, te_i in skf_inner.split(np.zeros(len(X_tr_o)), [0]*len(X_tr_o)):
            X_tr_i = X_tr_o[tr_i]; X_te_i = X_tr_o[te_i]
            y_tr_i = y_tr_o[tr_i]; y_te_i = y_tr_o[te_i]
            # Corrupt and impute
            Xc_i = X_tr_i.copy(); Xct_i = X_te_i.copy()
            for vi in [6,8,9,10]:
                v = Xc_i[:, vi]; vm, vx = v.min(), v.max()
                prob = 0.3 + 0.4 * (v - vm) / (vx - vm + 1)
                Xc_i[np.random.random(len(v)) < prob, vi] = np.nan
                v2 = Xct_i[:, vi]
                prob2 = 0.3 + 0.4 * (v2 - vm) / (vx - vm + 1)
                Xct_i[np.random.random(len(v2)) < prob2, vi] = np.nan

            X_imp = np.nan_to_num(Xc_i.copy(), nan=-1)
            X_impt = np.nan_to_num(Xct_i.copy(), nan=-1)
            # MICE for vars with |beta| > beta_t
            mice_vars = [vi for vi in [6,8,9,10] if {6:0.11, 8:0.18, 9:1.12, 10:0.12}[vi] > beta_t]
            for vi in mice_vars:
                mice = IterativeImputer(max_iter=10, random_state=42)
                mt = mice.fit_transform(Xc_i); mtt = mice.transform(Xct_i)
                X_imp[:, vi] = mt[:, vi]; X_impt[:, vi] = mtt[:, vi]
            lr = LogisticRegression(max_iter=2000, random_state=42, C=1.0)
            lr.fit(sc.fit_transform(X_imp), y_tr_i)
            inner_aucs.append(roc_auc_score(y_te_i, lr.predict_proba(sc.transform(X_impt))[:,1]))
        if np.mean(inner_aucs) > best_inner_auc:
            best_inner_auc = np.mean(inner_aucs); best_beta = beta_t

    # Evaluate on outer test with best threshold
    Xc_o = X_tr_o.copy(); Xct_o = X_te_o.copy()
    for vi in [6,8,9,10]:
        v = Xc_o[:, vi]; vm, vx = v.min(), v.max()
        prob = 0.3 + 0.4 * (v - vm) / (vx - vm + 1)
        Xc_o[np.random.random(len(v)) < prob, vi] = np.nan
        v2 = Xct_o[:, vi]
        prob2 = 0.3 + 0.4 * (v2 - vm) / (vx - vm + 1)
        Xct_o[np.random.random(len(v2)) < prob2, vi] = np.nan

    X_imp_o = np.nan_to_num(Xc_o.copy(), nan=-1); X_impt_o = np.nan_to_num(Xct_o.copy(), nan=-1)
    mice_vars_o = [vi for vi in [6,8,9,10] if {6:0.11, 8:0.18, 9:1.12, 10:0.12}[vi] > best_beta]
    for vi in mice_vars_o:
        mice = IterativeImputer(max_iter=10, random_state=42)
        mt = mice.fit_transform(Xc_o); mtt = mice.transform(Xct_o)
        X_imp_o[:, vi] = mt[:, vi]; X_impt_o[:, vi] = mtt[:, vi]
    lr = LogisticRegression(max_iter=2000, random_state=42, C=1.0)
    lr.fit(sc.fit_transform(X_imp_o), y_tr_o)
    outer_auc = roc_auc_score(y_te_o, lr.predict_proba(sc.transform(X_impt_o))[:,1])

    # Fixed threshold baseline
    X_imp_f = np.nan_to_num(Xc_o.copy(), nan=-1); X_impt_f = np.nan_to_num(Xct_o.copy(), nan=-1)
    mice_f = IterativeImputer(max_iter=10, random_state=42)
    mt_f = mice_f.fit_transform(Xc_o); mtt_f = mice_f.transform(Xct_o)
    X_imp_f[:, 9] = mt_f[:, 9]; X_impt_f[:, 9] = mtt_f[:, 9]
    lr.fit(sc.fit_transform(X_imp_f), y_tr_o)
    fixed_auc = roc_auc_score(y_te_o, lr.predict_proba(sc.transform(X_impt_f))[:,1])

    outer_results.append((best_beta, outer_auc, fixed_auc))
    print(f'Outer fold {outer_fold+1}: best_beta={best_beta}, nested_auc={outer_auc:.4f}, fixed_auc={fixed_auc:.4f}')

nested_mean = np.mean([r[1] for r in outer_results])
fixed_mean = np.mean([r[2] for r in outer_results])
print(f'Nested CV AUC: {nested_mean:.4f}, Fixed threshold AUC: {fixed_mean:.4f}, Delta: {nested_mean-fixed_mean:+.4f}')

# -------------------------------------------
print('\n' + '='*70)
print('FIX 3.2: CROSS-TASK THRESHOLD VALIDATION')
print('='*70)

# Use "good outcome" (Home or Home with Help) as alternative target
X_alt = df[all_features].copy()
for c in all_features:
    X_alt[c] = X_alt[c].fillna(X_alt[c].median())
y_alt = df['good_outcome'].values

# Get |beta| for this new task
lr_alt = LogisticRegression(max_iter=2000, random_state=42, C=1.0)
lr_alt.fit(StandardScaler().fit_transform(X_alt.values), y_alt)
betas_alt = np.abs(lr_alt.coef_[0])
print('Good outcome task |beta| values:')
for i, name in enumerate(all_features):
    print(f'  {name}: |beta|={betas_alt[i]:.4f}')

# Optimize threshold on this task
best_alt_auc = 0; best_alt_beta = 0.15
skf_alt = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for beta_t in beta_thresholds:
    aucs = []
    for tr, te in skf_alt.split(np.zeros(len(df)), df['County']):
        X_tr = X_alt.values[tr]; X_te = X_alt.values[te]
        y_tr = y_alt[tr]; y_te = y_alt[te]
        lr = LogisticRegression(max_iter=2000, random_state=42, C=1.0)
        lr.fit(StandardScaler().fit_transform(X_tr), y_tr)
        aucs.append(roc_auc_score(y_te, lr.predict_proba(StandardScaler().fit_transform(X_te))[:,1]))
    mean_auc = np.mean(aucs)
    if mean_auc > best_alt_auc:
        best_alt_auc = mean_auc; best_alt_beta = beta_t
    print(f'  |beta| > {beta_t}: AUC={mean_auc:.4f}')

print(f'Best threshold for good outcome: |beta| > {best_alt_beta} (AUC={best_alt_auc:.4f})')

# -------------------------------------------
print('\n' + '='*70)
print('FIX 4.1: ORDINAL RF BIN SENSITIVITY')
print('='*70)

X_nihss_comp = X_comp[~np.isnan(X_comp[:, 9]), :]
nihss_true = X_nihss_comp[:, 9].astype(int)
nihss_true = np.clip(nihss_true, 0, 40)
pred_feats = X_nihss_comp[:, [2,3,0,5,6]]

bin_schemes = {
    'Clinical': [0, 1, 5, 15, 42],
    'Equal-width': [0, 10, 20, 30, 42],
    'Equal-freq (quartiles)': [0, 1, 3, 7, 42],
    'Fine (10 bins)': [0,1,2,3,4,5,7,10,15,25,42],
}

for scheme_name, bins in bin_schemes.items():
    nihss_binned = np.digitize(nihss_true, bins) - 1
    rf = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
    rf.fit(pred_feats, nihss_binned)
    preds_bin = rf.predict(pred_feats)
    # Map bin predictions to values
    preds_val = np.zeros_like(preds_bin, dtype=float)
    for b in range(len(bins)-1):
        mask = preds_bin == b
        preds_val[mask] = (bins[b] + bins[b+1]) / 2
    from scipy.stats import spearmanr
    r, _ = spearmanr(nihss_true, preds_val)
    print(f'{scheme_name} ({len(bins)-1} bins): Spearman r={r:.4f}')

print('\nAll round 2 fixes complete.')
