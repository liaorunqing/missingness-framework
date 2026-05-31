"""Compare imputation strategies WITHOUT missingness indicators."""
import pandas as pd, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
import warnings; warnings.filterwarnings('ignore')

df = pd.read_excel('StrokeDataRepositoryV3.xlsx')
df['is_male'] = (df['Sex']=='M').astype(float)
df['is_hemorrhage'] = (df['Enc - Primary ICD10 Diagnosis (Billing Code)']=='Hemorrhage').astype(float)
df['is_tia'] = (df['Enc - Primary ICD10 Diagnosis (Billing Code)']=='TIA').astype(float)
df['nihss_raw'] = pd.to_numeric(df['NIHSS'], errors='coerce')
df['systolic_raw'] = pd.to_numeric(df['Systolic Extraction'], errors='coerce')
df['glucose_raw'] = pd.to_numeric(df['Blood Glucose (mg/dL)'], errors='coerce')
df['ldl_raw'] = pd.to_numeric(df['LDL (mg/dL)'], errors='coerce')
df['hba1c_raw'] = pd.to_numeric(df['Hemoglobin A1C (%)'], errors='coerce')
df['troponin_val'] = df['Troponin 1 (N;Normal; (less than 0.05 ng/mL), H;High)'].map({'H':1,'N':0}).astype(float)
df['expired'] = df['Discharge Disposition Summary'].isin(['Expired','Hospice']).astype(int)
for cn, cc in [('Aspirin','Aspirin x=yes'),('HTN','Hypertension Medications x=yes'),
               ('Hyperlipid','Hyperlipidemia x=yes'),('Diabetes','Diabetes x=yes'),('Depr','Depression x=yes')]:
    df[f'{cn}_val'] = df[cc].notna().astype(float)
    df[f'{cn}_miss'] = df[cc].isna().astype(float)
df['HbA1C_na'] = df['Hemoglobin A1C (%)'].astype(str).str.contains('not avail',na=False).astype(float)
df['Troponin_na'] = df['Troponin 1 (N;Normal; (less than 0.05 ng/mL), H;High)'].astype(str).str.contains('not avail',na=False).astype(float)
df['LDL_na'] = df['LDL (mg/dL)'].astype(str).str.contains('not avail',na=False).astype(float)
df['NIHSS_na'] = df['nihss_raw'].isna().astype(float)

all_features = ['Age','is_male','is_hemorrhage','is_tia','Calendar Days in Hospital',
                'systolic_raw','glucose_raw','ldl_raw','hba1c_raw','nihss_raw','troponin_val',
                'Aspirin_val','HTN_val','Hyperlipid_val','Diabetes_val','Depr_val']
miss_indicators = ['Aspirin_miss','HTN_miss','Hyperlipid_miss','Diabetes_miss','Depr_miss',
                   'HbA1C_na','Troponin_na','LDL_na','NIHSS_na']

y = df['expired'].values
counties = df['County'].values
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
folds = list(skf.split(np.zeros(len(y)), counties))
sc = StandardScaler()
results = {}

for fold_idx, (tr, te) in enumerate(folds):
    X_raw_tr = df[all_features].values[tr].astype(float)
    X_raw_te = df[all_features].values[te].astype(float)
    X_miss_tr = df[miss_indicators].values[tr]
    X_miss_te = df[miss_indicators].values[te]
    ytr, yte = y[tr], y[te]
    fold_r = {}

    # CatBoost raw NaN (native handling, no imputation)
    cb = CatBoostClassifier(iterations=200, depth=5, learning_rate=0.05, random_seed=42, verbose=False, allow_writing_files=False)
    cb.fit(X_raw_tr, ytr)
    fold_r['CatBoost raw NaN'] = roc_auc_score(yte, cb.predict_proba(X_raw_te)[:,1])

    # Complete-case LR
    cc_tr = ~np.isnan(X_raw_tr).any(axis=1); cc_te = ~np.isnan(X_raw_te).any(axis=1)
    if cc_tr.sum() > 50 and cc_te.sum() > 10:
        lr = LogisticRegression(max_iter=2000, random_state=42, C=1.0)
        lr.fit(sc.fit_transform(X_raw_tr[cc_tr]), ytr[cc_tr])
        fold_r['Complete-case LR'] = roc_auc_score(yte[cc_te], lr.predict_proba(sc.transform(X_raw_te[cc_te]))[:,1])

    # Different imputation strategies (NO indicators)
    for imp_name, imp_fn in [
        ('Median', lambda X: SimpleImputer(strategy='median').fit_transform(X)),
        ('Mean', lambda X: SimpleImputer(strategy='mean').fit_transform(X)),
        ('MICE (15 iter)', lambda X: IterativeImputer(max_iter=15, random_state=42).fit_transform(X)),
        ('MICE (30 iter)', lambda X: IterativeImputer(max_iter=30, random_state=42).fit_transform(X)),
        ('-1 Flag for MNAR', lambda X: np.nan_to_num(SimpleImputer(strategy='median').fit_transform(X), nan=-1)),
    ]:
        X_imp_tr = imp_fn(X_raw_tr.copy()); X_imp_te = imp_fn(X_raw_te.copy())
        # LR
        lr = LogisticRegression(max_iter=2000, random_state=42, C=1.0)
        lr.fit(sc.fit_transform(X_imp_tr), ytr)
        fold_r[f'LR {imp_name}'] = roc_auc_score(yte, lr.predict_proba(sc.transform(X_imp_te))[:,1])
        # XGBoost
        xgb = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42, eval_metric='logloss', verbosity=0)
        xgb.fit(sc.fit_transform(X_imp_tr), ytr)
        fold_r[f'XGB {imp_name}'] = roc_auc_score(yte, xgb.predict_proba(sc.transform(X_imp_te))[:,1])
        # CatBoost
        cb = CatBoostClassifier(iterations=200, depth=5, learning_rate=0.05, random_seed=42, verbose=False, allow_writing_files=False)
        cb.fit(X_imp_tr, ytr)
        fold_r[f'CB {imp_name}'] = roc_auc_score(yte, cb.predict_proba(X_imp_te)[:,1])

    # Median + Indicators (reference)
    imp = SimpleImputer(strategy='median'); X_imp_tr = imp.fit_transform(X_raw_tr); X_imp_te = imp.transform(X_raw_te)
    Xc_tr = np.concatenate([X_imp_tr, X_miss_tr], 1); Xc_te = np.concatenate([X_imp_te, X_miss_te], 1)
    lr = LogisticRegression(max_iter=2000, random_state=42, C=1.0)
    lr.fit(sc.fit_transform(Xc_tr), ytr)
    fold_r['LR Median+Ind'] = roc_auc_score(yte, lr.predict_proba(sc.transform(Xc_te))[:,1])
    xgb = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42, eval_metric='logloss', verbosity=0)
    xgb.fit(sc.fit_transform(Xc_tr), ytr)
    fold_r['XGB Median+Ind'] = roc_auc_score(yte, xgb.predict_proba(sc.transform(Xc_te))[:,1])
    cb = CatBoostClassifier(iterations=200, depth=5, learning_rate=0.05, random_seed=42, verbose=False, allow_writing_files=False)
    cb.fit(Xc_tr, ytr)
    fold_r['CB Median+Ind'] = roc_auc_score(yte, cb.predict_proba(Xc_te)[:,1])

    for k, v in fold_r.items(): results.setdefault(k, []).append(v)
    print(f'Fold {fold_idx+1}: Median={fold_r["LR Median"]:.4f}, MICE={fold_r["LR MICE (15 iter)"]:.4f}, +Ind={fold_r["CB Median+Ind"]:.4f}')

# Print final comparison
print('\n' + '='*75)
print('IMPUTATION STRATEGY COMPARISON (NO missingness indicators, 5-fold CV)')
print('='*75)
print(f'  {"Method":<35s} {"AUC":>8s} {"Std":>6s} {"vs Median LR":>10s}')
print('  ' + '-'*62)
median_lr = np.nanmean(results['LR Median'])
for name in sorted(results.keys(), key=lambda n: -np.nanmean(results[n])):
    aucs = [x for x in results[name] if not np.isnan(x)]
    if not aucs: continue
    m = np.mean(aucs); s = np.std(aucs)
    print(f'  {name:<35s} {m:>8.4f} {s:>6.4f} {m-median_lr:>+10.4f}')

print('\n' + '='*75)
print('KEY TAKEAWAY')
print('='*75)
best_no_ind = max(np.mean([x for x in results[k] if not np.isnan(x)]) for k in results if 'Ind' not in k and '+' not in k)
best_with_ind = np.mean(results['CB Median+Ind'])
print(f'  Best AUC WITHOUT indicators: {best_no_ind:.4f}')
print(f'  Best AUC WITH indicators:    {best_with_ind:.4f}')
print(f'  Indicator gain:              {best_with_ind - best_no_ind:+.4f}')
print(f'')
print(f'  Imputation improvement (Median -> MICE, no ind):')
mice_lr = np.mean(results['LR MICE (15 iter)'])
mice_cb = np.mean(results['CB MICE (15 iter)'])
print(f'    LR:  Median={median_lr:.4f} -> MICE={mice_lr:.4f} (delta={mice_lr-median_lr:+.4f})')
print(f'    CB:  Median={np.mean(results["CB Median"]):.4f} -> MICE={mice_cb:.4f} (delta={mice_cb-np.mean(results["CB Median"]):+.4f})')
