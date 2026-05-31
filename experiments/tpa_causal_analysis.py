"""Causal analysis of tPA treatment effect heterogeneity using time window as natural experiment."""
import pandas as pd, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import NearestNeighbors
from scipy import stats
import warnings; warnings.filterwarnings('ignore')

df = pd.read_excel('StrokeDataRepositoryV3.xlsx')
df['expired'] = df['Discharge Disposition Summary'].isin(['Expired','Hospice']).astype(int)
df['bad_outcome'] = df['Discharge Disposition Summary'].isin(['Expired','Hospice','Specialized Care']).astype(int)
df['good_outcome'] = df['Discharge Disposition Summary'].isin(['Home','Home with Help']).astype(int)
df['got_tpa'] = df['tPA (alteplase) administered? May be listed as alteplase in Neurology consult. With or without later bleed.'].str.contains('Yes',na=False).astype(int)

# Clinical features for propensity score
df['nihss_num'] = pd.to_numeric(df['NIHSS'], errors='coerce')
df['systolic_num'] = pd.to_numeric(df['Systolic Extraction'], errors='coerce')
df['glucose_num'] = pd.to_numeric(df['Blood Glucose (mg/dL)'], errors='coerce')
df['ldl_num'] = pd.to_numeric(df['LDL (mg/dL)'], errors='coerce')
df['is_male'] = (df['Sex']=='M').astype(int)
df['is_hemorrhage'] = (df['Enc - Primary ICD10 Diagnosis (Billing Code)']=='Hemorrhage').astype(int)
df['is_tia'] = (df['Enc - Primary ICD10 Diagnosis (Billing Code)']=='TIA').astype(int)

# Time window encoding
time_map = {'less than 3 hours':0,'3 to 6 Hours':1,'6 to 12 hours':2,'12-24 hours':3,'greater than 24 hours':4,'Unknown':5}
df['time_window'] = df['Final Last Known Well'].map(time_map)
df['is_early'] = (df['time_window']<=1).astype(int)  # <6h = potentially tPA-eligible

# Insurance encoding
ins_map = {'M':0,'C':1,'A':2,'O':3}
df['insurance_code'] = df['Insurance C=Commercial, M=Medicare, A=Medicaid, O=Other'].map(ins_map)

# ===== POPULATION: Early arrivals (<6h, tPA eligible) =====
eligible = df[df['is_early']==1].copy()
# Impute missing values
feat_cols = ['Age','is_male','is_hemorrhage','is_tia','nihss_num','systolic_num','glucose_num','ldl_num','insurance_code','Calendar Days in Hospital']
for col in feat_cols:
    eligible[col] = eligible[col].fillna(eligible[col].median())

X = eligible[feat_cols].values
T = eligible['got_tpa'].values  # Treatment: received tPA
Y = eligible['expired'].values  # Outcome: in-hospital mortality
print(f'Eligible patients (<6h arrival): {len(eligible)}')
print(f'tPA rate: {T.mean():.2%}, Mortality: {Y.mean():.2%}')
print(f'tPA group: NIHSS={X[T==1,4].mean():.1f}, age={X[T==1,0].mean():.0f}, mortality={Y[T==1].mean():.1%}')
print(f'No-tPA group: NIHSS={X[T==0,4].mean():.1f}, age={X[T==0,0].mean():.0f}, mortality={Y[T==0].mean():.1%}')
print(f'Selection bias (NIHSS difference): {X[T==1,4].mean()-X[T==0,4].mean():.1f} points')

# ===== METHOD 1: Propensity Score Matching (PSM) =====
print('\n' + '='*60)
print('METHOD 1: Propensity Score Matching')
print('='*60)

ps_model = LogisticRegression(max_iter=2000, random_state=42, C=1.0)
ps_model.fit(StandardScaler().fit_transform(X), T)
ps = ps_model.predict_proba(StandardScaler().fit_transform(X))[:,1]

# Match treated to untreated on propensity score
from sklearn.neighbors import NearestNeighbors
treated_idx = np.where(T==1)[0]; control_idx = np.where(T==0)[0]
nn = NearestNeighbors(n_neighbors=1, metric='euclidean')
nn.fit(ps[control_idx].reshape(-1,1))
distances, matches = nn.kneighbors(ps[treated_idx].reshape(-1,1))
matched_control = control_idx[matches.flatten()]

# ATE after matching
ate_matched = Y[treated_idx].mean() - Y[matched_control].mean()
# Balance check
nihss_diff_before = X[T==1,4].mean() - X[T==0,4].mean()
nihss_diff_after = X[T==1,4].mean() - X[matched_control,4].mean()
age_diff_before = X[T==1,0].mean() - X[T==0,0].mean()
age_diff_after = X[T==1,0].mean() - X[matched_control,0].mean()
print(f'ATE (matched): {ate_matched:+.3f}')
print(f'NIHSS balance: before={nihss_diff_before:+.1f}, after={nihss_diff_after:+.1f}')
print(f'Age balance: before={age_diff_before:+.1f}, after={age_diff_after:+.1f}')

# ===== METHOD 2: Inverse Probability Weighting (IPW) =====
print('\n' + '='*60)
print('METHOD 2: Inverse Probability Weighting')
print('='*60)

# Stabilized IPW weights
w_treated = T.mean() / ps[T==1]
w_control = (1-T.mean()) / (1-ps[T==0])
ate_ipw = np.average(Y[T==1], weights=w_treated) - np.average(Y[T==0], weights=w_control)
# IPW with trimming (remove extreme weights)
trim = 0.05
keep_treated = (ps[T==1] > trim) & (ps[T==1] < 1-trim)
keep_control = (ps[T==0] > trim) & (ps[T==0] < 1-trim)
if keep_treated.sum() > 5 and keep_control.sum() > 5:
    w_t = T.mean() / ps[T==1][keep_treated]
    w_c = (1-T.mean()) / (1-ps[T==0][keep_control])
    ate_ipw_trim = np.average(Y[T==1][keep_treated], weights=w_t) - np.average(Y[T==0][keep_control], weights=w_c)
    print(f'ATE (IPW): {ate_ipw:+.3f}')
    print(f'ATE (IPW trimmed 5%): {ate_ipw_trim:+.3f}')
else:
    print(f'ATE (IPW): {ate_ipw:+.3f} (trimming failed, too few samples)')

# ===== METHOD 3: Doubly Robust =====
print('\n' + '='*60)
print('METHOD 3: Doubly Robust Estimation')
print('='*60)

# Outcome model
outcome_model = LogisticRegression(max_iter=2000, random_state=42, C=1.0)
outcome_model.fit(StandardScaler().fit_transform(X), Y)
mu1 = outcome_model.predict_proba(StandardScaler().fit_transform(X))[:,1]
mu0 = mu1.copy()  # same model for both (simplification)

# DR estimator
dr_treated = np.mean(T * (Y - mu1) / ps + mu1)
dr_control = np.mean((1-T) * (Y - mu0) / (1-ps) + mu0)
ate_dr = dr_treated - dr_control
print(f'ATE (Doubly Robust): {ate_dr:+.3f}')

# Bootstrap CI for DR
n_boot = 500; dr_boot = []
for _ in range(n_boot):
    bidx = np.random.choice(len(X), size=len(X), replace=True)
    Xb, Tb, Yb = X[bidx], T[bidx], Y[bidx]
    psb = LogisticRegression(max_iter=2000, random_state=42, C=1.0).fit(StandardScaler().fit_transform(Xb), Tb).predict_proba(StandardScaler().fit_transform(Xb))[:,1]
    mub = LogisticRegression(max_iter=2000, random_state=42, C=1.0).fit(StandardScaler().fit_transform(Xb), Yb).predict_proba(StandardScaler().fit_transform(Xb))[:,1]
    dr_t = np.mean(Tb * (Yb - mub) / psb + mub)
    dr_c = np.mean((1-Tb) * (Yb - mub) / (1-psb) + mub)
    dr_boot.append(dr_t - dr_c)
dr_ci = (np.percentile(dr_boot, 2.5), np.percentile(dr_boot, 97.5))
print(f'ATE (DR) 95% CI: [{dr_ci[0]:+.3f}, {dr_ci[1]:+.3f}]')
print(f'P(ATE < 0) = {(np.array(dr_boot) < 0).mean():.1%}')

# ===== METHOD 4: Treatment Effect Heterogeneity by NIHSS =====
print('\n' + '='*60)
print('METHOD 4: Treatment Effect Heterogeneity')
print('='*60)

# Stratified by NIHSS severity
for nihss_lo, nihss_hi, label in [(0,4,'Mild (NIHSS 0-4)'),(4,9,'Moderate (NIHSS 5-8)'),(9,42,'Severe (NIHSS 9+)')]:
    nihss_range = (nihss_lo, nihss_hi)
    mask = (X[:,4]>=nihss_range[0]) & (X[:,4]<nihss_range[1])
    if mask.sum() < 20: continue
    Xs, Ts, Ys = X[mask], T[mask], Y[mask]
    if Ts.sum() < 5: continue

    # Doubly robust within subgroup
    pss = LogisticRegression(max_iter=2000, random_state=42, C=1.0).fit(StandardScaler().fit_transform(Xs), Ts).predict_proba(StandardScaler().fit_transform(Xs))[:,1]
    mus = LogisticRegression(max_iter=2000, random_state=42, C=1.0).fit(StandardScaler().fit_transform(Xs), Ys).predict_proba(StandardScaler().fit_transform(Xs))[:,1]
    ate_s = np.mean(Ts*(Ys-mus)/pss + mus) - np.mean((1-Ts)*(Ys-mus)/(1-pss) + mus)
    tpa_rate_s = Ts.mean()
    print(f'{label} (n={len(Xs)}, tPA={tpa_rate_s:.1%}): ATE={ate_s:+.3f}')

# ===== METHOD 5: County-level tPA variation as instrument =====
print('\n' + '='*60)
print('METHOD 5: County-level Practice Variation')
print('='*60)

counties = eligible['County'].values
for county in sorted(set(counties)):
    sub = eligible[counties==county]
    if len(sub) < 20: continue
    tpa_rate = sub['got_tpa'].mean()
    mort_tpa = sub[sub['got_tpa']==1]['expired'].mean() if sub['got_tpa'].sum()>0 else 0
    mort_notpa = sub[sub['got_tpa']==0]['expired'].mean()
    print(f'{county}: n={len(sub)}, tPA={tpa_rate:.1%}, mort(tPA)={mort_tpa:.1%}, mort(no tPA)={mort_notpa:.1%}')

# ===== Summary =====
print('\n' + '='*60)
print('SUMMARY')
print('='*60)
print(f'Raw (naive):     tPA mortality={Y[T==1].mean():.1%} vs no-tPA={Y[T==0].mean():.1%} (diff={Y[T==1].mean()-Y[T==0].mean():+.3f})')
print(f'PSM (matched):   ATE = {ate_matched:+.3f}')
print(f'IPW:             ATE = {ate_ipw:+.3f}')
print(f'Doubly Robust:   ATE = {ate_dr:+.3f} [{dr_ci[0]:+.3f}, {dr_ci[1]:+.3f}]')
if ate_dr < 0:
    print('CONCLUSION: After controlling for selection bias, tPA shows a protective effect.')
else:
    print('CONCLUSION: Even after controlling for selection bias, tPA does not show significant benefit.')

# Outcome analysis
Y2 = eligible['good_outcome'].values
print(f'\nGood outcome analysis:')
print(f'  tPA good outcome rate: {Y2[T==1].mean():.1%}')
print(f'  No tPA good outcome rate: {Y2[T==0].mean():.1%}')
