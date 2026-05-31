"""Baseline methods for dual missingness experiments."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer, SimpleImputer


def run_baseline(X_train, y_train, X_test, y_test, method='erm_median',
                 M_train=None, M_test=None, random_state=42):
    """
    Evaluate a single baseline method.

    Methods:
      - erm_median: median imputation + LogisticRegression
      - erm_median_mlp: median imputation + MLP
      - mice_lr: MICE (IterativeImputer) + LogisticRegression
      - mice_mlp: MICE + MLP
      - naive_concat_lr: median imputation + missingness indicators + LR
      - naive_concat_mlp: median imputation + missingness indicators + MLP
      - hgb_native: HistGradientBoosting (native NaN support)
    """
    # ---- Imputation ----
    if method.startswith('erm_median'):
        imp = SimpleImputer(strategy='median')
        X_train_imp = imp.fit_transform(X_train)
        X_test_imp = imp.transform(X_test)

    elif method.startswith('mice'):
        imp = IterativeImputer(max_iter=10, random_state=random_state)
        X_train_imp = imp.fit_transform(X_train)
        X_test_imp = imp.transform(X_test)

    elif method.startswith('naive_concat'):
        imp = SimpleImputer(strategy='median')
        X_train_imp = imp.fit_transform(X_train)
        X_test_imp = imp.transform(X_test)
        # Concatenate missingness indicators
        X_train_imp = np.concatenate([X_train_imp, M_train], axis=1)
        X_test_imp = np.concatenate([X_test_imp, M_test], axis=1)

    elif method == 'hgb_native':
        clf = HistGradientBoostingClassifier(random_state=random_state, max_iter=200)
        clf.fit(X_train, y_train)
        y_pred = clf.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_pred)
        acc = accuracy_score(y_test, y_pred > 0.5)
        return {'auc': auc, 'acc': acc}

    else:
        raise ValueError(f'Unknown method: {method}')

    # ---- Scaling ----
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train_imp)
    X_test_s = scaler.transform(X_test_imp)

    # ---- Classifier ----
    if method.endswith('_lr'):
        clf = LogisticRegression(max_iter=2000, random_state=random_state, C=1.0)
    elif method.endswith('_mlp'):
        clf = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500,
                           random_state=random_state, early_stopping=True,
                           alpha=0.001, batch_size=64)
    else:
        clf = LogisticRegression(max_iter=2000, random_state=random_state, C=1.0)

    clf.fit(X_train_s, y_train)
    y_pred = clf.predict_proba(X_test_s)[:, 1]
    auc = roc_auc_score(y_test, y_pred)
    acc = accuracy_score(y_test, y_pred > 0.5)

    return {'auc': auc, 'acc': acc}


def run_all_baselines(X, y, M_all, folds, methods=None, verbose=True):
    """Run all baseline methods with 5-fold CV."""
    if methods is None:
        methods = ['erm_median_lr', 'erm_median_mlp', 'mice_lr', 'mice_mlp',
                   'naive_concat_lr', 'naive_concat_mlp', 'hgb_native']

    results = {m: {'auc': [], 'acc': []} for m in methods}

    for fold_idx, (train_idx, test_idx) in enumerate(folds):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        M_train, M_test = M_all[train_idx], M_all[test_idx]

        for method in methods:
            res = run_baseline(X_train, y_train, X_test, y_test, method=method,
                              M_train=M_train, M_test=M_test)
            results[method]['auc'].append(res['auc'])
            results[method]['acc'].append(res['acc'])

        if verbose:
            print(f'  Fold {fold_idx+1}/{len(folds)} done')

    # Aggregate
    summary = {}
    for method in methods:
        aucs = results[method]['auc']
        summary[method] = {
            'auc_mean': np.mean(aucs),
            'auc_std': np.std(aucs),
        }

    return summary, results
