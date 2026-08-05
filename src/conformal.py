"""
Split Conformal Prediction for ordinal outcomes.

Uses a Weighted Rank Probability Score (WRPS) as the nonconformity
measure, which penalises prediction errors proportionally to their
ordinal distance — unlike standard CP which treats all class errors
equally.

Reference: Vovk et al. (2005), Algorithmic Learning in a Random World.
"""
import numpy as np


# ---------------------------------------------------------------------------
# WRPS nonconformity score
# ---------------------------------------------------------------------------

def wrps_nonconformity(pred_cumprobs, true_label, weights=None):
    """Weighted Rank Probability Score as nonconformity measure.

    For ordinal outcome with K classes and K-1 cumulative thresholds:
        s(x, y) = sum_{k=0}^{K-2} w_k * (F_hat(k|x) - 1{y <= k})^2

    where F_hat(k|x) = P(Y <= k | x) is the predicted cumulative probability.

    This penalises errors proportionally to the number of thresholds
    where the prediction disagrees with the truth — a larger ordinal
    error produces a larger nonconformity score.

    Parameters
    ----------
    pred_cumprobs : ndarray of shape (K-1,)
        Cumulative probabilities F(k|x) for k = 0, ..., K-2.
    true_label : int
        True class label in {0, ..., K-1}.
    weights : ndarray of shape (K-1,) or None
        Per-threshold weights. Default: equal weights.

    Returns
    -------
    score : float
        Nonconformity score (lower = more conforming).
    """
    K = len(pred_cumprobs) + 1
    if weights is None:
        weights = np.ones(K - 1)

    score = 0.0
    for k in range(K - 1):
        indicator = 1.0 if true_label <= k else 0.0
        score += weights[k] * (pred_cumprobs[k] - indicator) ** 2
    return score


def standard_nonconformity(proba, true_label):
    """Standard nonconformity: 1 - P(Y = true_label | x).

    Ignores ordinal structure.  Used as a baseline for comparison.
    """
    return 1.0 - proba[true_label]


# ---------------------------------------------------------------------------
# Split Conformal Prediction
# ---------------------------------------------------------------------------

def build_conformal_prediction_set(
    cal_cumprobs, y_cal,
    test_cumprobs,
    alpha=0.10,
    nonconformity_fn=wrps_nonconformity,
    weights=None,
):
    """Build prediction sets using split conformal prediction.

    Parameters
    ----------
    cal_cumprobs : ndarray of shape (n_cal, K-1)
        Cumulative probabilities for calibration samples.
    y_cal : ndarray of shape (n_cal,)
        True labels for calibration samples.
    test_cumprobs : ndarray of shape (n_test, K-1)
        Cumulative probabilities for test samples.
    alpha : float
        Significance level. Coverage >= 1 - alpha is guaranteed.
    nonconformity_fn : callable
        Nonconformity score function.
    weights : ndarray or None
        Passed to nonconformity_fn.

    Returns
    -------
    prediction_sets : list of list of int
        Prediction set for each test sample.
    q_hat : float
        Calibrated quantile threshold.
    """
    K = cal_cumprobs.shape[1] + 1
    n_cal = len(y_cal)

    # Step 1: compute calibration nonconformity scores
    cal_scores = np.array([
        nonconformity_fn(cal_cumprobs[i], y_cal[i], weights)
        if nonconformity_fn == wrps_nonconformity
        else nonconformity_fn(
            _cumprobs_to_proba(cal_cumprobs[i]), y_cal[i]
        )
        for i in range(n_cal)
    ])

    # Step 2: compute quantile threshold
    q_level = np.ceil((n_cal + 1) * (1 - alpha)) / n_cal
    q_hat = np.quantile(cal_scores, min(q_level, 1.0), method='higher')

    # Step 3: build prediction sets
    prediction_sets = []
    for i in range(len(test_cumprobs)):
        pred_set = []
        for k in range(K):
            if nonconformity_fn == wrps_nonconformity:
                score_k = wrps_nonconformity(test_cumprobs[i], k, weights)
            else:
                proba = _cumprobs_to_proba(test_cumprobs[i])
                score_k = standard_nonconformity(proba, k)
            if score_k <= q_hat:
                pred_set.append(k)
        prediction_sets.append(pred_set)

    return prediction_sets, q_hat


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_conformal(prediction_sets, y_test, K=None):
    """Evaluate conformal prediction set quality.

    Returns
    -------
    dict with keys:
        coverage : float — fraction where true label is in prediction set
        avg_set_size : float — mean number of classes per prediction set
        empty_rate : float — fraction of empty prediction sets (should be ~0)
        conditional_coverage : dict — coverage per true class
        set_size_distribution : dict — histogram of set sizes
    """
    n = len(y_test)
    coverage = np.mean([y_test[i] in prediction_sets[i] for i in range(n)])
    avg_set_size = np.mean([len(s) for s in prediction_sets])
    empty_rate = np.mean([len(s) == 0 for s in prediction_sets])

    # Conditional coverage per class
    K = K or max(y_test) + 1
    conditional_coverage = {}
    for k in range(K):
        idx = [i for i in range(n) if y_test[i] == k]
        if len(idx) > 0:
            cov_k = np.mean([y_test[i] in prediction_sets[i] for i in idx])
        else:
            cov_k = np.nan
        conditional_coverage[k] = cov_k

    # Set size distribution
    sizes = [len(s) for s in prediction_sets]
    set_size_dist = {sz: sizes.count(sz) / n for sz in sorted(set(sizes))}

    return {
        'coverage': coverage,
        'avg_set_size': avg_set_size,
        'empty_rate': empty_rate,
        'conditional_coverage': conditional_coverage,
        'set_size_distribution': set_size_dist,
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _cumprobs_to_proba(cumprobs):
    """Convert cumulative probabilities to class probabilities."""
    K = len(cumprobs) + 1
    proba = np.zeros(K)
    proba[0] = cumprobs[0]
    for k in range(1, K - 1):
        proba[k] = cumprobs[k] - cumprobs[k - 1]
    proba[K - 1] = 1.0 - cumprobs[K - 2]
    proba = np.clip(proba, 1e-15, 1.0)
    proba /= proba.sum()
    return proba
