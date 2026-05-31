"""
Controlled experiment: Prove that proper imputation beats naive imputation.
Take 'complete' patients → introduce artificial missingness → compare recovery.
"""
import pandas as pd, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
import warnings; warnings.filterwarnings('ignore')

df = pd.read_excel('StrokeDataRepositoryV3.xlsx')
df['is_male'] = (df['Sex']=='M').astype(float)
df['is_hemorrhage'] = (df['Enc - Primary ICD10 Diagnosis (Billing Code)']=='Hemorrhage').astype(float)
df['is_tia'] = (df['Enc - Primary ICD10 Diagnosis (Billing Code)']=='TIA').astype(float)
for src, tgt in [('NIHSS','nihss_num'),('Systolic Extraction','systolic_num'),
                  ('Blood Glucose (mg/dL)','glucose_num'),('LDL (mg/dL)','ldl_num'),
                  ('Hemoglobin A1C (%)','hba1c_num')]:
    df[tgt] = pd.to_numeric(df[src], errors='coerce')
df['troponin_val'] = df['Troponin 1 (N;Normal; (less than 0.05 ng/mL), H;High)'].map({'H':1,'N':0}).astype(float)
df['expired'] = df['Discharge Disposition Summary'].isin(['Expired','Hospice']).astype(int)
for cn, cc in [('Aspirin','Aspirin x=yes'),('HTN','Hypertension Medications x=yes'),
               ('Hyperlipid','Hyperlipidemia x=yes'),('Diabetes','Diabetes x=yes'),('Depression','Depression x=yes')]:
    df[f'{cn}_val'] = df[cc].notna().astype(float)

all_features = ['Age','is_male','is_hemorrhage','is_tia','Calendar Days in Hospital',
                'systolic_num','glucose_num','ldl_num','hba1c_num','nihss_num','troponin_val',
                'Aspirin_val','HTN_val','Hyperlipid_val','Diabetes_val','Depression_val']

# Get complete patients (≤1 missing)
n_miss = df[all_features].isna().sum(axis=1)
complete = df[n_miss <= 1].copy()
for col in all_features:
    complete[col] = complete[col].fillna(complete[col].median())
X_complete = complete[all_features].values
y_complete = complete['expired'].values

print(f'Complete patients: {len(complete)}')
print(f'Oracle features: {len(all_features)}')
print(f'Outcome prevalence: {y_complete.mean():.1%}')

# ---- EXPERIMENT: Introduce artificial missingness, then recover ----
n_repeats = 30  # 30 random seeds for stability
sc = StandardScaler()

# Variables to corrupt and their types
corrupt_vars = [
    # (index in all_features, name, type, mechanism_to_test)
    (11, 'Aspirin_val', 'binary', 'MNAR_recording'),
    (8, 'hba1c_num', 'continuous', 'MNAR_test'),
    (9, 'nihss_num', 'ordinal', 'MNAR_severity'),
    (6, 'ldl_num', 'continuous', 'MNAR_test'),
    (10, 'troponin_val', 'binary', 'MNAR_test'),
]

results = {}
# Strategy functions
def strat_median(X):
    return SimpleImputer(strategy='median').fit_transform(X)

def strat_mice(X):
    return IterativeImputer(max_iter=15, random_state=42).fit_transform(X)

def strat_neg1(X):
    return np.nan_to_num(X, nan=-1)

def strat_zero(X):
    return np.nan_to_num(X, nan=0)

def corrupt_mnar(X, col_idx, seed):
    rng = np.random.RandomState(seed)
    vals = X[:, col_idx]
    vmin, vmax = vals.min(), vals.max()
    prob = 0.3 + 0.4 * (vals - vmin) / (vmax - vmin + 1)
    return rng.random(len(X)) < prob

def corrupt_mar(X, col_idx, seed):
    rng = np.random.RandomState(seed)
    return X[:, 0] > rng.uniform(50, 90, len(X))

experiments = [
    ('MNAR_value_dependent', corrupt_mnar,
     [('Median', strat_median), ('MICE', strat_mice), ('Neg1_flag', strat_neg1), ('Zero_flag', strat_zero)]),
    ('MAR_based_on_age', corrupt_mar,
     [('Median', strat_median), ('MICE', strat_mice), ('Neg1_flag', strat_neg1)]),
]

for mechanism_name, corruption_fn, strats in experiments:
    print(f'\n{"="*70}')
    print(f'Mechanism: {mechanism_name}')
    print(f'{"="*70}')

    for var_idx, var_name, var_type, mech in corrupt_vars:
        print(f'\n  Variable: {var_name} ({var_type})')

        for strat_name, strat_fn in strats:
            recovery_gaps = []

            for seed in range(n_repeats):
                # Split: 70% train, 30% test
                rng = np.random.RandomState(seed)
                idx = rng.permutation(len(X_complete))
                n_train = int(0.7 * len(X_complete))
                train_idx, test_idx = idx[:n_train], idx[n_train:]

                X_train = X_complete[train_idx].copy()
                X_test = X_complete[test_idx].copy()
                y_train = y_complete[train_idx]
                y_test = y_complete[test_idx]

                # Oracle: train and test on CLEAN data
                Xtr_s = sc.fit_transform(X_train); Xte_s = sc.transform(X_test)
                lr = LogisticRegression(max_iter=2000, random_state=42, C=1.0)
                lr.fit(Xtr_s, y_train)
                oracle_auc = roc_auc_score(y_test, lr.predict_proba(Xte_s)[:, 1])

                # Corrupt: introduce missingness in the target variable
                miss_mask_train = corruption_fn(X_train, var_idx, seed)
                miss_mask_test = corruption_fn(X_test, var_idx, seed + 1000)
                X_corrupt_train = X_train.copy()
                X_corrupt_test = X_test.copy()
                X_corrupt_train[miss_mask_train, var_idx] = np.nan
                X_corrupt_test[miss_mask_test, var_idx] = np.nan

                # Apply imputation
                X_imp_train = strat_fn(X_corrupt_train.copy())
                X_imp_test = strat_fn(X_corrupt_test.copy())

                # Retrain + evaluate on imputed data
                Xtr_s2 = sc.fit_transform(X_imp_train); Xte_s2 = sc.transform(X_imp_test)
                lr.fit(Xtr_s2, y_train)
                recovered_auc = roc_auc_score(y_test, lr.predict_proba(Xte_s2)[:, 1])

                recovery_gaps.append(oracle_auc - recovered_auc)

            mean_gap = np.mean(recovery_gaps)
            std_gap = np.std(recovery_gaps)
            print(f'    {strat_name:<12s}: Oracle={oracle_auc:.4f} -> Recovery gap={mean_gap:.4f} +/- {std_gap:.4f}')
            results.setdefault((mechanism_name, var_name), {})[strat_name] = (mean_gap, std_gap)

# ---- Summary: Best strategy per variable type ----
print('\n' + '='*70)
print('BEST IMPUTATION STRATEGY PER VARIABLE TYPE')
print('='*70)
for mech in ['MNAR_value_dependent', 'MAR_based_on_age']:
    print(f'\n{mech}:')
    for var_idx, var_name, var_type, _ in corrupt_vars:
        best_strat = None; best_gap = float('inf')
        for strat_name in ['Median', 'MICE', 'Neg1_flag', 'Zero_flag']:
            key = (mech, var_name)
            if key in results and strat_name in results[key]:
                gap, _ = results[key][strat_name]
                if gap < best_gap:
                    best_gap = gap; best_strat = strat_name
        if best_strat:
            print(f'  {var_name} ({var_type}): Best={best_strat} (gap={best_gap:.4f})')
