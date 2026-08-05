"""
Evaluation metrics for ordinal classification.

Includes:
- Quadratic Weighted Kappa (QWK)
- Ordinal Brier Score
- Per-class calibration metrics
- Statistical tests (Nadeau-Bengio corrected t-test, Wilcoxon, Cohen's d)
"""
import numpy as np
from sklearn.metrics import confusion_matrix
from scipy.stats import wilcoxon, ttest_rel, norm


# ---------------------------------------------------------------------------
# Ordinal agreement metrics
# ---------------------------------------------------------------------------

def quadratic_weighted_kappa(y_true, y_pred, n_classes=5):
    """Quadratic Weighted Kappa for ordinal classification.

    QWK measures agreement beyond chance, with quadratic penalisation
    for disagreement.  Values: 1 = perfect, 0 = chance, <0 = worse than chance.
    """
    cm = confusion_matrix(y_true, y_pred, labels=range(n_classes)).astype(np.float64)
    n = cm.sum()
    if n == 0:
        return 0.0

    # Quadratic weight matrix: w_ij = ((i - j) / (K-1))^2
    w = np.zeros((n_classes, n_classes))
    for i in range(n_classes):
        for j in range(n_classes):
            w[i, j] = ((i - j) / (n_classes - 1)) ** 2

    # Expected matrix under independence
    row_sum = cm.sum(axis=1)
    col_sum = cm.sum(axis=0)
    E = np.outer(row_sum, col_sum) / n

    num = np.sum(w * cm)
    den = np.sum(w * E)
    if den < 1e-12:
        return 1.0
    return 1.0 - num / den


def mean_absolute_error(y_true, y_pred):
    """Mean absolute error (ordinal-aware distance)."""
    return np.mean(np.abs(y_true - y_pred))


def per_class_recall(y_true, y_pred, n_classes=5):
    """Per-class recall."""
    cm = confusion_matrix(y_true, y_pred, labels=range(n_classes))
    recalls = np.zeros(n_classes)
    for c in range(n_classes):
        row_sum = cm[c].sum()
        recalls[c] = cm[c, c] / max(row_sum, 1)
    return recalls


def per_class_precision(y_true, y_pred, n_classes=5):
    """Per-class precision."""
    cm = confusion_matrix(y_true, y_pred, labels=range(n_classes))
    precisions = np.zeros(n_classes)
    for c in range(n_classes):
        col_sum = cm[:, c].sum()
        precisions[c] = cm[c, c] / max(col_sum, 1)
    return precisions


def ordinal_distance_distribution(y_true, y_pred):
    """Distribution of |y_pred - y_true| (ordinal error distances)."""
    dists = np.abs(y_true - y_pred)
    max_dist = max(y_true.max(), y_pred.max())
    hist = np.bincount(dists, minlength=int(max_dist) + 1) / len(dists)
    return hist


# ---------------------------------------------------------------------------
# Calibration metrics
# ---------------------------------------------------------------------------

def ordinal_brier_score(y_true, y_prob, n_classes=5):
    """Multiclass Brier score (mean squared error of probability predictions).

    y_prob: (n_samples, n_classes) array of predicted class probabilities.
    """
    y_onehot = np.zeros((len(y_true), n_classes))
    y_onehot[np.arange(len(y_true)), y_true] = 1.0
    return np.mean(np.sum((y_prob - y_onehot) ** 2, axis=1))


def calibration_intercept_slope(y_true, y_prob, n_classes=5):
    """Compute calibration intercept and slope per class via logistic recalibration.

    For each class k, fits: logit(P(y=k)) = a_k + b_k * logit(pred_prob_k)
    Returns arrays of intercepts and slopes.
    """
    intercepts = np.zeros(n_classes)
    slopes = np.zeros(n_classes)
    eps = 1e-12

    for k in range(n_classes):
        y_bin = (y_true == k).astype(float)
        p_k = np.clip(y_prob[:, k], eps, 1 - eps)

        # Simple linear regression on logit scale
        logit_p = np.log(p_k / (1 - p_k))
        # Avoid extreme values
        finite = np.isfinite(logit_p)
        if finite.sum() < 10:
            intercepts[k] = np.nan
            slopes[k] = np.nan
            continue

        from numpy.linalg import lstsq
        X_cal = np.column_stack([np.ones(finite.sum()), logit_p[finite]])
        coef, _, _, _ = lstsq(X_cal, y_bin[finite], rcond=None)
        intercepts[k] = coef[0]
        slopes[k] = coef[1]

    return intercepts, slopes


def expected_calibration_error(y_true, y_prob, n_bins=10):
    """Expected Calibration Error (ECE) — binned version."""
    n_samples = len(y_true)
    confidences = np.max(y_prob, axis=1)
    predictions = np.argmax(y_prob, axis=1)
    accuracies = (predictions == y_true).astype(float)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        n_bin = in_bin.sum()
        if n_bin > 0:
            bin_acc = accuracies[in_bin].mean()
            bin_conf = confidences[in_bin].mean()
            ece += (n_bin / n_samples) * np.abs(bin_acc - bin_conf)

    return ece


# ---------------------------------------------------------------------------
# Effect sizes
# ---------------------------------------------------------------------------

def cohens_d(x, y, paired=True):
    """Cohen's d effect size.

    paired=True  -> d = mean_diff / std_diff  (within-subject)
    paired=False -> d = (mean_x - mean_y) / pooled_std
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    diff = x - y

    if paired:
        d = np.mean(diff) / max(np.std(diff, ddof=1), 1e-12)
    else:
        nx, ny = len(x), len(y)
        pooled_std = np.sqrt(
            ((nx - 1) * np.std(x, ddof=1) ** 2 + (ny - 1) * np.std(y, ddof=1) ** 2)
            / (nx + ny - 2)
        )
        d = (np.mean(x) - np.mean(y)) / max(pooled_std, 1e-12)
    return d


def hedges_g(x, y, paired=True):
    """Hedges' g (bias-corrected Cohen's d)."""
    d = cohens_d(x, y, paired=paired)
    n = len(x)
    # Correction factor
    if paired:
        correction = 1.0 - 3.0 / (4 * n - 5)
    else:
        correction = 1.0 - 3.0 / (4 * (n + n) - 9)
    return d * correction


# ---------------------------------------------------------------------------
# Statistical tests for CV comparisons
# ---------------------------------------------------------------------------

def nadeau_bengio_t_test(scores_a, scores_b, n_train, n_test, n_folds=5, n_repeats=1):
    """Nadeau-Bengio corrected resampled t-test for k-fold CV.

    Accounts for the dependence between CV folds by inflating the variance.

    Parameters
    ----------
    scores_a, scores_b : arrays of shape (n_repeats * n_folds,) or (n_folds,)
        Per-fold scores for the two models.
    n_train, n_test : int
        Number of training and test samples used in each fold.
    n_folds : int
        Number of CV folds.
    n_repeats : int
        Number of CV repeats (1 for single k-fold).

    Returns
    -------
    t_stat : float
    p_value : float
    """
    scores_a = np.asarray(scores_a).ravel()
    scores_b = np.asarray(scores_b).ravel()
    diffs = scores_a - scores_b
    n = len(diffs)

    mean_diff = np.mean(diffs)
    var_diff = np.var(diffs, ddof=1)

    # Nadeau-Bengio variance correction
    correction = (1.0 / n) + (n_test / n_train)
    corrected_var = var_diff * correction

    if corrected_var < 1e-15:
        return 0.0, 1.0

    t_stat = mean_diff / np.sqrt(corrected_var)
    df = n - 1
    from scipy.stats import t as tdist
    p_value = 2.0 * tdist.sf(np.abs(t_stat), df)
    return t_stat, p_value


def wilcoxon_signed_rank_test(scores_a, scores_b):
    """Wilcoxon signed-rank test (appropriate when folds are not independent)."""
    diffs = np.asarray(scores_a).ravel() - np.asarray(scores_b).ravel()
    # Filter zero differences
    diffs = diffs[np.abs(diffs) > 1e-12]
    if len(diffs) == 0:
        return 0.0, 1.0
    try:
        stat, p = wilcoxon(diffs)
        return stat, p
    except Exception:
        return 0.0, 1.0


def compare_models(scores_dict, method_names, metric_name,
                   n_train=None, n_test=None):
    """Run all pairwise comparisons with corrected tests.

    Returns a list of dicts with comparison results.
    """
    results = []
    k = len(method_names)

    for i in range(k):
        for j in range(i + 1, k):
            a = np.asarray(scores_dict[method_names[i]]).ravel()
            b = np.asarray(scores_dict[method_names[j]]).ravel()

            # Paired t-test
            t_t, p_t = ttest_rel(a, b)

            # Nadeau-Bengio (if n_train/n_test known)
            if n_train is not None and n_test is not None:
                t_nb, p_nb = nadeau_bengio_t_test(a, b, n_train, n_test)
            else:
                t_nb, p_nb = t_t, p_t

            # Wilcoxon
            _, p_w = wilcoxon_signed_rank_test(a, b)

            # Effect size
            d = cohens_d(a, b, paired=True)
            g = hedges_g(a, b, paired=True)

            results.append({
                'method_a': method_names[i],
                'method_b': method_names[j],
                'mean_a': np.mean(a),
                'mean_b': np.mean(b),
                'delta': np.mean(a) - np.mean(b),
                'cohens_d': d,
                'hedges_g': g,
                't_stat': t_t,
                'p_ttest': p_t,
                't_nb': t_nb,
                'p_nb': p_nb,
                'p_wilcoxon': p_w,
            })

    return results
