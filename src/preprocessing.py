"""
Stroke data preprocessing with fold-internal pipeline.

ALL data-dependent transforms (imputation, scaling, spline fitting,
category merging) happen INSIDE each CV fold.  No test-fold information
leaks into training.

Feature system (51 features total):
  Group A (6 NaN-as-absent comorbidity flags):
    Aspirin, HTN_meds, Hyperlipidemia, Diabetes, Depression, Anticoagulant
  Group B (10 explicit-missingness indicators):
    NIHSS_miss, Systolic_miss, Glucose_miss, LDL_miss, A1C_miss,
    Troponin_miss, LKW_unknown, Under4_5h_unknown, BP_cat_miss, Smoking_miss
  Explicit Yes/No binary:
    Prev_stroke
  Nonlinear expansions (controlled by `nonlinear` flag):
    NIHSS_log = log(1 + NIHSS)
    NIHSS_x_Age = NIHSS * Age
    Age_spline_{1,2,3} = cubic spline basis (3 knots)
  Others: demographics, insurance, county, admission vitals/labs
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, SplineTransformer

# ---------------------------------------------------------------------------
# Constants — Group A and Group B definitions
# ---------------------------------------------------------------------------

GROUP_A_NAMES = [
    'Aspirin', 'HTN_meds', 'Hyperlipidemia',
    'Diabetes', 'Depression', 'Anticoagulant'
]
"""Group A: NaN = condition absent (informative absence). No missingness indicator."""

GROUP_B_NAMES = [
    'NIHSS', 'Systolic', 'Glucose', 'LDL', 'A1C',
    'Troponin', 'LKW_time', 'Under4_5h', 'BP_category', 'Smoking'
]
"""Group B: NaN = test not ordered / not recorded. Gets {imputed_value, missingness_indicator}."""

# ---------------------------------------------------------------------------
# Raw feature extraction (deterministic, no data-dependent fitting)
# ---------------------------------------------------------------------------

def _extract_features(df):
    """
    Extract raw features from the stroke dataset.
    All operations here are DETERMINISTIC mappings — no fitting from data.

    Returns
    -------
    X_dict : dict of {feature_name: np.ndarray}
    y : np.ndarray (5-class ordinal labels)
    """
    features = {}

    # ---- Outcome ----
    ordinal_map = {
        'Home': 0, 'Home with Help': 1, 'Specialized Care': 2,
        'Hospice': 3, 'Expired': 4,
    }
    y = df[df.columns[3]].map(ordinal_map).values.astype(int)

    # ---- Demographics ----
    features['Age'] = df['Age'].values.astype(float)
    features['Sex_M'] = (df['Sex'] == 'M').astype(int).values

    # Race (merge Indigenous n=1 into Other)
    race_merged = df['Race'].replace({'Indigenous': 'Other'})
    for col in pd.get_dummies(race_merged, prefix='Race', drop_first=True).columns:
        features[col] = pd.get_dummies(race_merged, prefix='Race', drop_first=True)[col].values.astype(int)

    # Insurance
    ins_dummies = pd.get_dummies(df[df.columns[7]], prefix='Ins', drop_first=True)
    for col in ins_dummies.columns:
        features[col] = ins_dummies[col].values.astype(int)

    # County (merge Cortland/Tompkins n=1 into Cortland)
    county_merged = df['County'].replace({'Cortland/Tompkins': 'Cortland'})
    county_dummies = pd.get_dummies(county_merged, prefix='County', drop_first=True)
    for col in county_dummies.columns:
        features[col] = county_dummies[col].values.astype(int)

    # Service status
    service_raw = df[df.columns[29]].astype(str).str.strip()
    features['Underserved'] = (~service_raw.str.startswith('No')).astype(int).values

    # First visit
    visit_str = df[df.columns[1]].astype(str).str.strip()
    features['First_visit'] = visit_str.str.startswith('1 ').astype(int).values

    # ---- Group A: NaN-as-absent comorbidity/medication flags ----
    group_a_col_map = [
        (df.columns[22], 'Aspirin'),
        (df.columns[23], 'HTN_meds'),
        (df.columns[24], 'Hyperlipidemia'),
        (df.columns[25], 'Diabetes'),
        (df.columns[26], 'Depression'),
        (df.columns[35], 'Anticoagulant'),
    ]
    for col, name in group_a_col_map:
        features[name] = df[col].notna().astype(int).values

    # ---- Previous stroke: EXPLICIT Yes/No (NOT NaN-as-absent!) ----
    prev_raw = df[df.columns[27]].astype(str).str.strip().str.lower()
    features['Prev_stroke'] = (prev_raw == 'yes').astype(int).values

    # ---- Smoking (categorical, has missing) ----
    # NaN sentinel: "not avail" is mapped to NaN so that _impute() handles
    # it consistently with other Group B features using the training-fold median.
    smoke_map = {'No': 0, 'Former': 1, 'Former ': 1, 'Yes': 2, 'not avail': np.nan}
    smoke_vals = df[df.columns[21]].map(smoke_map).values.astype(float)
    features['Smoking_miss'] = np.isnan(smoke_vals).astype(int)
    smoke_vals = np.nan_to_num(smoke_vals, nan=0.0)
    features['Smoking'] = smoke_vals

    # ---- NIHSS (numeric, has missing) ----
    nihss_vals = pd.to_numeric(df[df.columns[32]], errors='coerce').values.astype(float)
    features['NIHSS_miss'] = np.isnan(nihss_vals).astype(int)
    # Placeholder — will be imputed inside fold
    features['NIHSS'] = np.where(np.isnan(nihss_vals), 0.0, nihss_vals)

    # ---- LKW time (categorical, has missing) ----
    lkw_map = {
        'less than 3 hours': 0, '3 to 6 Hours': 1, '6 to 12 hours': 2,
        '12-24 hours': 3, 'greater than 24 hours': 4, 'Unknown': -1,
    }
    lkw_vals = df[df.columns[9]].map(lkw_map).values.astype(float)
    features['LKW_unknown'] = (lkw_vals == -1).astype(int)
    lkw_vals[lkw_vals == -1] = 4.0
    features['LKW_time'] = lkw_vals

    # ---- Under 4.5h (binary, has missing) ----
    under_map = {'Yes': 1, 'No': 0, 'Unknown': 0}
    under_vals = df[df.columns[10]].map(under_map).values.astype(float)
    features['Under4_5h_unknown'] = (df[df.columns[10]] == 'Unknown').astype(int).values
    features['Under4_5h'] = under_vals

    # ---- Systolic BP (numeric, has missing) ----
    sys_vals = pd.to_numeric(df[df.columns[12]], errors='coerce').values.astype(float)
    features['Systolic_miss'] = np.isnan(sys_vals).astype(int)
    features['Systolic'] = np.where(np.isnan(sys_vals), 0.0, sys_vals)

    # ---- BP category (categorical, has missing) ----
    bp_map = {'L': 0, 'N': 1, 'E': 2, 'H1': 3, 'H2': 4, 'HC': 5, 'not avail': -1}
    bp_vals = df[df.columns[13]].map(bp_map).values.astype(float)
    features['BP_cat_miss'] = (bp_vals == -1).astype(int)
    bp_vals[bp_vals == -1] = 2.0
    features['BP_category'] = bp_vals

    # ---- Glucose (numeric, has missing) ----
    glu_vals = pd.to_numeric(df[df.columns[14]], errors='coerce').values.astype(float)
    features['Glucose_miss'] = np.isnan(glu_vals).astype(int)
    features['Glucose'] = np.where(np.isnan(glu_vals), 0.0, glu_vals)

    # ---- LDL (numeric, has missing) ----
    ldl_vals = pd.to_numeric(df[df.columns[16]], errors='coerce').values.astype(float)
    features['LDL_miss'] = np.isnan(ldl_vals).astype(int)
    features['LDL'] = np.where(np.isnan(ldl_vals), 0.0, ldl_vals)

    # ---- A1C (numeric with '<3.8', '>14.0' bounds, has missing) ----
    a1c_raw = df[df.columns[18]].astype(str).str.strip()
    a1c_clean = a1c_raw.str.replace('<', '').str.replace('>', '')
    a1c_vals = pd.to_numeric(a1c_clean, errors='coerce').values.astype(float)
    features['A1C_miss'] = np.isnan(a1c_vals).astype(int)
    features['A1C'] = np.where(np.isnan(a1c_vals), 0.0, a1c_vals)

    # ---- Troponin (CATEGORICAL: N/H/not avail — NOT numeric) ----
    trop_map = {'N': 0, 'H': 1, 'not avail': -1, 'not avail ': -1}
    trop_vals = df[df.columns[20]].map(trop_map).values.astype(float)
    features['Troponin_miss'] = (trop_vals == -1).astype(int)
    trop_vals[trop_vals == -1] = 0.0
    features['Troponin'] = trop_vals

    # ---- Drug panel (binary) ----
    drug_raw = df[df.columns[31]].astype(str).str.strip().str.lower()
    features['Drug_panel_pos'] = (drug_raw == 'yes').astype(int).values

    return features, y


# ---------------------------------------------------------------------------
# StrokePreprocessor — fold-internal pipeline
# ---------------------------------------------------------------------------

class StrokePreprocessor:
    """Preprocessing pipeline that fits ONLY on training-fold data.

    Usage (inside CV):
        pp = StrokePreprocessor(nonlinear=True)
        X_train = pp.fit_transform(X_raw_dict, y_train=None)
        X_test = pp.transform(X_raw_dict_test)

    The raw dict must contain all features from _extract_features().
    """

    def __init__(self, nonlinear=True):
        self.nonlinear = nonlinear

        # State — populated by fit()
        self.scaler_ = StandardScaler()
        self.spline_ = SplineTransformer(n_knots=4, degree=3, include_bias=False)
        self._fitted = False

        # Imputation medians — computed from training fold
        self._median_nihss_ = None
        self._median_systolic_ = None
        self._median_glucose_ = None
        self._median_ldl_ = None
        self._median_a1c_ = None
        self._median_smoking_ = None

        # Column order (fixed after first fit)
        self.feature_names_ = None

    # ------- fit ------

    def fit(self, X_raw, y=None):
        """Fit all data-dependent transformers on TRAINING data only.

        Parameters
        ----------
        X_raw : dict or DataFrame
            Raw features from _extract_features().
        """
        if isinstance(X_raw, pd.DataFrame):
            X_raw = {c: X_raw[c].values for c in X_raw.columns}

        age_vals = X_raw['Age'].astype(float)

        # Helper: get or compute missingness mask
        def _miss_mask(raw_dict, base_name):
            miss_key = f'{base_name}_miss'
            if miss_key in raw_dict:
                return raw_dict[miss_key].astype(bool)
            # Auto-detect from NaN in the base feature
            vals = raw_dict.get(base_name, np.zeros(1))
            return np.isnan(vals.astype(float))

        # Compute medians from training fold (use non-missing values)
        def _safe_median(raw_dict, base_name):
            mask = _miss_mask(raw_dict, base_name)
            vals = raw_dict.get(base_name, np.zeros(1)).astype(float)
            nonmiss = vals[~mask]
            return np.median(nonmiss) if len(nonmiss) > 0 else 0.0

        self._median_nihss_ = _safe_median(X_raw, 'NIHSS')
        self._median_systolic_ = _safe_median(X_raw, 'Systolic')
        self._median_glucose_ = _safe_median(X_raw, 'Glucose')
        self._median_ldl_ = _safe_median(X_raw, 'LDL')
        self._median_a1c_ = _safe_median(X_raw, 'A1C')
        self._median_smoking_ = _safe_median(X_raw, 'Smoking')

        # Fit age spline FIRST (before _assemble() uses it for nonlinear features)
        self.spline_.fit(age_vals.reshape(-1, 1))

        # Fit scaler on assembled matrix (spline is already fitted)
        temp_X = self._assemble(X_raw, age_vals)
        self.scaler_.fit(temp_X)

        # Determine and freeze column order
        self.feature_names_ = self._get_feature_names(X_raw, age_vals, temp_X.shape[1])

        self._fitted = True
        return self

    # ------- transform ------

    def transform(self, X_raw):
        """Apply fitted transforms to new data."""
        if not self._fitted:
            raise RuntimeError("StrokePreprocessor must be fit() before transform()")
        if isinstance(X_raw, pd.DataFrame):
            X_raw = {c: X_raw[c].values for c in X_raw.columns}

        age_vals = X_raw['Age'].astype(float)
        temp_X = self._assemble(X_raw, age_vals)
        X_scaled = self.scaler_.transform(temp_X)
        return X_scaled

    def fit_transform(self, X_raw, y=None):
        """Fit on X_raw and return transformed array."""
        self.fit(X_raw, y)
        return self.transform(X_raw)

    # ------- internal helpers ------

    def _miss_mask(self, raw_dict, base_name):
        """Get or auto-compute missingness mask for a base feature."""
        miss_key = f'{base_name}_miss'
        if miss_key in raw_dict:
            return raw_dict[miss_key].astype(bool)
        vals = raw_dict.get(base_name, np.zeros(1)).astype(float)
        return np.isnan(vals)

    def _ensure_miss(self, raw_dict, base_name):
        """Ensure a _miss key exists, creating it from NaN if needed."""
        miss_key = f'{base_name}_miss'
        if miss_key not in raw_dict:
            vals = raw_dict.get(base_name, np.zeros(1)).astype(float)
            raw_dict[miss_key] = np.isnan(vals).astype(int)
        return raw_dict

    def _impute(self, X_raw):
        """Apply training-fold medians to impute missing values."""
        X = dict(X_raw)
        medians = {
            'NIHSS': self._median_nihss_, 'Systolic': self._median_systolic_,
            'Glucose': self._median_glucose_, 'LDL': self._median_ldl_,
            'A1C': self._median_a1c_, 'Smoking': self._median_smoking_,
        }
        for base, med in medians.items():
            mask = self._miss_mask(X, base)
            X[base] = np.where(mask, med, X[base].astype(float))
        # Ensure _miss keys exist for assembly
        for base in medians:
            X = self._ensure_miss(X, base)
        return X

    def _assemble(self, X_raw, age_vals):
        """Assemble the full feature matrix (before scaling)."""
        X = self._impute(X_raw)

        # Ensure all expected keys exist (with safe defaults if missing)
        _expected_miss_keys = [
            'NIHSS_miss', 'Systolic_miss', 'Glucose_miss', 'LDL_miss', 'A1C_miss',
            'Troponin_miss', 'LKW_unknown', 'Under4_5h_unknown', 'BP_cat_miss',
        ]
        for k in _expected_miss_keys:
            if k not in X:
                X[k] = np.zeros(len(X['Age']), dtype=int)

        columns = []

        # Demographics & basic features (order matters — must be consistent)
        columns.append(X['Age'])
        columns.append(X['Sex_M'])

        # Race dummies
        for k in sorted(X.keys()):
            if k.startswith('Race_'):
                columns.append(X[k])

        # Insurance dummies
        for k in sorted(X.keys()):
            if k.startswith('Ins_'):
                columns.append(X[k])

        # County dummies
        for k in sorted(X.keys()):
            if k.startswith('County_'):
                columns.append(X[k])

        columns.append(X['Underserved'])
        columns.append(X['First_visit'])

        # Group A comorbidities
        for name in GROUP_A_NAMES:
            columns.append(X[name])

        # Prev_stroke (explicit Yes/No)
        columns.append(X['Prev_stroke'])

        # Smoking + missingness
        columns.append(X['Smoking'])
        columns.append(X['Smoking_miss'])

        # Admission vitals & labs (Group B)
        for base in ['NIHSS', 'LKW_time', 'Under4_5h', 'Systolic', 'BP_category',
                      'Glucose', 'LDL', 'A1C', 'Troponin']:
            columns.append(X[base])
        # Missingness indicators
        for base in ['NIHSS_miss', 'LKW_unknown', 'Under4_5h_unknown', 'Systolic_miss',
                      'BP_cat_miss', 'Glucose_miss', 'LDL_miss', 'A1C_miss', 'Troponin_miss']:
            columns.append(X[base])

        columns.append(X['Drug_panel_pos'])

        # Nonlinear expansions
        if self.nonlinear:
            nihss_imputed = X['NIHSS']
            columns.append(np.log1p(nihss_imputed))              # NIHSS_log
            columns.append(nihss_imputed * age_vals)             # NIHSS_x_Age

            # Age splines (fit on training fold only)
            spline_feat = self.spline_.transform(age_vals.reshape(-1, 1))
            for j in range(spline_feat.shape[1]):
                columns.append(spline_feat[:, j])

        X_matrix = np.column_stack(columns).astype(float)
        return X_matrix

    def _get_feature_names(self, X_raw_sample, age_vals_sample, n_cols):
        """Generate feature names by tracing _assemble() with a small sample.

        This guarantees names match the actual assembled columns exactly,
        regardless of which dummy variable categories appear in the data.
        """
        # Re-run _assemble logic to get column indices per category
        names = []

        # Demographics & basic features
        names.append('Age')
        names.append('Sex_M')

        # Race dummies (dynamic — use sorted keys from raw data)
        for k in sorted(X_raw_sample.keys()):
            if k.startswith('Race_'):
                names.append(k)

        # Insurance dummies
        for k in sorted(X_raw_sample.keys()):
            if k.startswith('Ins_'):
                names.append(k)

        # County dummies
        for k in sorted(X_raw_sample.keys()):
            if k.startswith('County_'):
                names.append(k)

        names.append('Underserved')
        names.append('First_visit')

        # Group A comorbidities
        names.extend(GROUP_A_NAMES)

        # Prev_stroke
        names.append('Prev_stroke')

        # Smoking + missingness
        names.append('Smoking')
        names.append('Smoking_miss')

        # Group B base values
        for base in ['NIHSS', 'LKW_time', 'Under4_5h', 'Systolic', 'BP_category',
                      'Glucose', 'LDL', 'A1C', 'Troponin']:
            names.append(base)

        # Group B missingness indicators
        for base in ['NIHSS_miss', 'LKW_unknown', 'Under4_5h_unknown', 'Systolic_miss',
                      'BP_cat_miss', 'Glucose_miss', 'LDL_miss', 'A1C_miss', 'Troponin_miss']:
            names.append(base)

        names.append('Drug_panel_pos')

        # Nonlinear expansions
        if self.nonlinear:
            names.append('NIHSS_log')
            names.append('NIHSS_x_Age')
            n_spline = self.spline_.transform(age_vals_sample.reshape(-1, 1)).shape[1]
            for j in range(n_spline):
                names.append(f'Age_spline_{j+1}')

        # Verify consistency
        if len(names) != n_cols:
            raise RuntimeError(
                f'Feature name count ({len(names)}) does not match '
                f'assembled columns ({n_cols}). '
                f'Race keys: {[k for k in sorted(X_raw_sample.keys()) if k.startswith("Race_")]}, '
                f'Ins keys: {[k for k in sorted(X_raw_sample.keys()) if k.startswith("Ins_")]}, '
                f'County keys: {[k for k in sorted(X_raw_sample.keys()) if k.startswith("County_")]}'
            )
        return names


# ---------------------------------------------------------------------------
# Convenience loaders
# ---------------------------------------------------------------------------

def load_raw_data(filepath):
    """Load raw data and return (features_dict, y_labels, raw_dataframe).

    features_dict contains ALL raw features BEFORE any imputation or scaling.
    Use StrokePreprocessor to fit/transform.
    """
    df = pd.read_excel(filepath)
    features_dict, y = _extract_features(df)
    return features_dict, y, df


def load_raw_features_df(filepath, nonlinear=True):
    """Load, fit preprocessor on full data (for inspection only — NOT for CV).

    WARNING: This fits the preprocessor on ALL data.  Use ONLY for
    exploratory analysis, feature importance on the full dataset,
    or generating descriptive statistics.  For CV results, use
    StrokePreprocessor inside each fold.
    """
    features_dict, y, df = load_raw_data(filepath)
    preprocessor = StrokePreprocessor(nonlinear=nonlinear)
    X = preprocessor.fit_transform(features_dict)
    feature_names = preprocessor.feature_names_
    return X, y, feature_names, preprocessor
