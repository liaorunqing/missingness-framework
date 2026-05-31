"""Data preprocessing for Dual Missingness experiment."""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

COMORB_COLS = ['Aspirin x=yes', 'Hypertension Medications x=yes',
               'Hyperlipidemia x=yes', 'Diabetes x=yes', 'Depression x=yes']

LAB_COLS = {
    'HbA1C': 'Hemoglobin A1C (%)',
    'Troponin': 'Troponin 1 (N;Normal; (less than 0.05 ng/mL), H;High)',
    'LDL': 'LDL (mg/dL)',
    'NIHSS_raw': 'NIHSS',
}


def load_and_preprocess(path='StrokeDataRepositoryV3.xlsx'):
    df = pd.read_excel(path)

    # ---- Build missingness matrices ----
    # Mechanism A: Comorbidity recording gaps (NaN)
    M_comorb = np.zeros((len(df), len(COMORB_COLS)), dtype=np.float32)
    for i, col in enumerate(COMORB_COLS):
        M_comorb[:, i] = df[col].isna().astype(np.float32)
        df[f'{col}_value'] = df[col].notna().astype(np.float32)

    # Mechanism B: Lab test not ordered ("not avail" / "unknown")
    M_lab = np.zeros((len(df), len(LAB_COLS)), dtype=np.float32)
    for i, (tag, col) in enumerate(LAB_COLS.items()):
        if col == 'NIHSS':
            M_lab[:, i] = (df[col].astype(str).str.lower().str.strip() == 'unknown').astype(np.float32)
        else:
            M_lab[:, i] = df[col].astype(str).str.lower().str.contains('not avail', na=False).astype(np.float32)

    # ---- Build structured features ----
    df['is_male'] = (df['Sex'] == 'M').astype(np.float32)
    df['is_hemorrhage'] = (df['Enc - Primary ICD10 Diagnosis (Billing Code)'] == 'Hemorrhage').astype(np.float32)
    df['is_tia'] = (df['Enc - Primary ICD10 Diagnosis (Billing Code)'] == 'TIA').astype(np.float32)
    df['nihss_num'] = pd.to_numeric(df['NIHSS'], errors='coerce').astype(np.float32)
    df['systolic_num'] = pd.to_numeric(df['Systolic Extraction'], errors='coerce').astype(np.float32)
    df['glucose_num'] = pd.to_numeric(df['Blood Glucose (mg/dL)'], errors='coerce').astype(np.float32)
    df['ldl_num'] = pd.to_numeric(df['LDL (mg/dL)'], errors='coerce').astype(np.float32)

    structured_cols = ['Age', 'is_male', 'is_hemorrhage', 'is_tia',
                       'Calendar Days in Hospital', 'systolic_num', 'glucose_num',
                       'ldl_num', 'nihss_num']

    X_struct = df[structured_cols].copy()
    for col in X_struct.columns:
        X_struct[col] = pd.to_numeric(X_struct[col], errors='coerce').astype(np.float32)

    # ---- Outcomes ----
    y_mortality = df['Discharge Disposition Summary'].isin(['Expired', 'Hospice']).astype(int).values
    y_bad_outcome = df['Discharge Disposition Summary'].isin(
        ['Expired', 'Hospice', 'Specialized Care']).astype(int).values

    # ---- County for stratification ----
    counties = df['County'].values

    # ---- Stroke type for auxiliary task ----
    stroke_map = {'Ischemic': 0, 'TIA': 1, 'Hemorrhage': 2}
    y_stroke = df['Enc - Primary ICD10 Diagnosis (Billing Code)'].map(stroke_map).values

    return {
        'X_struct': X_struct.values.astype(np.float32),
        'M_comorb': M_comorb,          # (N, 5)
        'M_lab': M_lab,                # (N, 4)
        'M_all': np.concatenate([M_comorb, M_lab], axis=1),  # (N, 9)
        'y_mortality': y_mortality,
        'y_bad_outcome': y_bad_outcome,
        'y_stroke': y_stroke,
        'counties': counties,
        'feature_names': structured_cols,
        'comorb_names': COMORB_COLS,
        'lab_names': list(LAB_COLS.keys()),
    }


def impute_median(X):
    """Median imputation."""
    X_imp = X.copy()
    for j in range(X.shape[1]):
        col = X[:, j]
        mask = np.isnan(col)
        if mask.any():
            X_imp[mask, j] = np.nanmedian(col)
    return X_imp


def get_folds(counties, n_folds=5, seed=42):
    """Generate stratified folds ensuring county representation."""
    from sklearn.model_selection import StratifiedKFold
    np.random.seed(seed)
    unique_counties = np.unique(counties)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = list(skf.split(np.arange(len(counties)), counties))
    return folds
