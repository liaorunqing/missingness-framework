"""
Cumulative logit (proportional odds) ordinal regression.

Key fix: monotonic threshold reparameterization replaces np.sort().
Instead of sorting thresholds post-hoc, we parameterise:

    theta_0 = alpha_0
    theta_k = theta_{k-1} + softplus(delta_k) + epsilon,  k = 1, ..., K-2

where epsilon > 0 ensures strict monotonicity.  The optimisation works
with unconstrained (alpha_0, delta_1, ..., delta_{K-2}).
"""
import numpy as np
from scipy.special import expit as sigmoid


# ---------------------------------------------------------------------------
# Threshold parameterisation
# ---------------------------------------------------------------------------

def delta_to_theta(delta, n_classes, eps=1e-6):
    """Map unconstrained delta params to strictly monotonic thresholds.

    Parameters
    ----------
    delta : ndarray of shape (n_classes - 1,)
        delta[0] = alpha_0 (free intercept)
        delta[1:] = log-scale increments
    n_classes : int
    eps : float
        Minimum gap between adjacent thresholds.

    Returns
    -------
    theta : ndarray of shape (n_classes - 1,)
        Strictly increasing thresholds: theta_0 < theta_1 < ... < theta_{K-2}
    """
    K = n_classes
    theta = np.zeros(K - 1)
    theta[0] = delta[0]
    for k in range(1, K - 1):
        theta[k] = theta[k - 1] + np.log1p(np.exp(delta[k])) + eps
    return theta


def theta_to_delta(theta, eps=1e-6):
    """Inverse map: strictly monotonic thresholds -> unconstrained delta.

    Given theta_0 < theta_1 < ... < theta_{K-2} produced by delta_to_theta(),
    recover the unconstrained delta parameters:
        delta_0 = theta_0
        delta_k = softplus^{-1}(theta_k - theta_{k-1} - eps)
                = log(exp(theta_k - theta_{k-1} - eps) - 1)

    A floor of 1e-15 is enforced on the gap to avoid log(0) or log(negative)
    when consecutive thresholds are at the minimum separation.
    """
    K = len(theta) + 1
    delta = np.zeros(K - 1)
    delta[0] = theta[0]
    for k in range(1, K - 1):
        gap = max(theta[k] - theta[k - 1] - eps, 1e-15)
        # softplus inverse: delta = log(exp(gap) - 1)
        # Use expm1 for numerical stability when gap is moderate;
        # for very small gap (< 1e-3), log(gap) is a good approximation.
        if gap > 1e-3:
            delta[k] = np.log(np.expm1(gap))
        else:
            delta[k] = np.log(gap)
    return delta


# ---------------------------------------------------------------------------
# Unpack parameters
# ---------------------------------------------------------------------------

def unpack_params(params, p, n_classes):
    """Split flat param vector into (weights, thresholds).

    Parameters
    ----------
    params : ndarray of shape (p + n_classes - 1,)
        First p entries are weights w.
        Last (n_classes - 1) entries are DELTA parameters.
    p : int
        Number of features.
    n_classes : int
        Number of ordinal classes.

    Returns
    -------
    w : ndarray of shape (p,)
    theta : ndarray of shape (n_classes - 1,)
        Strictly monotonic thresholds.
    """
    w = params[:p]
    delta = params[p:]
    theta = delta_to_theta(delta, n_classes)
    return w, theta


def pack_params(w, theta, eps=1e-6):
    """Pack (weights, monotonic thresholds) into flat param vector."""
    delta = theta_to_delta(theta, eps)
    return np.concatenate([w, delta])


# ---------------------------------------------------------------------------
# Negative log-likelihood for cumulative logit
# ---------------------------------------------------------------------------

def ordinal_nll(params, X, y, n_classes, eps_prob=1e-15):
    """Negative log-likelihood for cumulative logit proportional odds model.

    Parameters
    ----------
    params : ndarray of shape (p + K - 1,)
        Flat (w, delta) vector.
    X : ndarray of shape (n, p)
        Feature matrix.
    y : ndarray of shape (n,)
        Integer labels 0, ..., K-1.
    n_classes : int
    eps_prob : float
        Probability clipping floor.

    Returns
    -------
    nll : float
        Average negative log-likelihood.
    """
    p = X.shape[1]
    w, theta = unpack_params(params, p, n_classes)
    logits = X @ w

    nll = 0.0
    for j in range(n_classes):
        mask = y == j
        if not np.any(mask):
            continue
        if j == 0:
            prob = sigmoid(theta[0] - logits[mask])
        elif j == n_classes - 1:
            prob = 1.0 - sigmoid(theta[-1] - logits[mask])
        else:
            prob = sigmoid(theta[j] - logits[mask]) - sigmoid(theta[j - 1] - logits[mask])
        prob = np.clip(prob, eps_prob, 1.0)
        nll -= np.sum(np.log(prob))

    return nll / X.shape[0]


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

def ordinal_predict(params, X, n_classes):
    """Predict ordinal class labels.

    The cumulative logit model defines:
        P(Y <= k | x) = sigma(theta_k - w^T x)

    For prediction we use the equivalent condition:
        P(Y > k | x) > 0.5  <=>  w^T x > theta_k

    since P(Y > k) = 1 - sigma(theta_k - w^T x) = sigma(w^T x - theta_k).

    Thus y_pred = sum_{k=0}^{K-2} 1{w^T x > theta_k}, which is consistent
    with the NLL formulation in ordinal_nll() that uses theta_k - w^T x.

    Parameters
    ----------
    params : ndarray of shape (p + K - 1,)
    X : ndarray of shape (n, p)
    n_classes : int

    Returns
    -------
    y_pred : ndarray of int, shape (n,)
    """
    p = X.shape[1]
    w, theta = unpack_params(params, p, n_classes)
    logits = X @ w
    y_pred = np.zeros(X.shape[0], dtype=int)
    for j in range(n_classes - 1):
        y_pred += (logits > theta[j]).astype(int)
    return np.clip(y_pred, 0, n_classes - 1)


def ordinal_predict_proba(params, X, n_classes, eps_prob=1e-15):
    """Predict class probabilities.

    Returns
    -------
    proba : ndarray of shape (n, n_classes)
    """
    p = X.shape[1]
    w, theta = unpack_params(params, p, n_classes)
    logits = X @ w
    n = X.shape[0]
    proba = np.zeros((n, n_classes))

    for j in range(n_classes):
        if j == 0:
            proba[:, j] = sigmoid(theta[0] - logits)
        elif j == n_classes - 1:
            proba[:, j] = 1.0 - sigmoid(theta[-1] - logits)
        else:
            proba[:, j] = sigmoid(theta[j] - logits) - sigmoid(theta[j - 1] - logits)

    proba = np.clip(proba, eps_prob, 1.0)
    proba /= proba.sum(axis=1, keepdims=True)
    return proba


# ---------------------------------------------------------------------------
# SCAD penalty
# ---------------------------------------------------------------------------

def scad_penalty(w, lam, gamma=3.7):
    """SCAD penalty value: sum_j p_SCAD(w_j; lambda, gamma)."""
    aw = np.abs(w)
    val = np.zeros_like(aw)
    m1 = aw <= lam
    m2 = (aw > lam) & (aw <= gamma * lam)
    m3 = aw > gamma * lam

    val[m1] = lam * aw[m1]
    val[m2] = (2 * gamma * lam * aw[m2] - aw[m2] ** 2 - lam ** 2) / (2 * (gamma - 1))
    val[m3] = lam ** 2 * (gamma + 1) / 2
    return np.sum(val)


def scad_subgradient(w, lam, gamma=3.7):
    """SCAD DC subgradient: xi = h'(w) where h(w) = lam*|w| - p_SCAD(w).

    Region 1 (|w| <= lam):       h'(w) = 0
    Region 2 (lam < |w| <= g*lam): h'(w) = (w - lam*sign(w)) / (g-1)
    Region 3 (|w| > g*lam):      h'(w) = lam * sign(w)
    """
    aw = np.abs(w)
    sw = np.sign(w)
    sw[sw == 0] = 1.0

    xi = np.zeros_like(w)
    m2 = (aw > lam) & (aw <= gamma * lam)
    xi[m2] = (w[m2] - lam * sw[m2]) / (gamma - 1)
    m3 = aw > gamma * lam
    xi[m3] = lam * sw[m3]
    return xi


def scad_dc_decomp(w, lam, gamma=3.7):
    """DC decomposition of SCAD: p_SCAD(w) = g(w) - h(w).

    g(w) = lam * |w|        (convex part)
    h(w) = lam*|w| - p_SCAD(w)  (convex part)
    """
    g = lam * np.sum(np.abs(w))
    h = lam * np.sum(np.abs(w)) - scad_penalty(w, lam, gamma)
    return g, h


# ---------------------------------------------------------------------------
# Initial thresholds
# ---------------------------------------------------------------------------

def init_thresholds(y, n_classes):
    """Initialize thresholds from marginal cumulative log-odds.

    theta_k = log(P(Y <= k) / P(Y > k))
    """
    n = len(y)
    cumsum = np.cumsum(np.bincount(y, minlength=n_classes))[:-1]
    cum = np.clip(cumsum / n, 0.01, 0.99)
    theta = np.log(cum / (1 - cum))
    return theta


# ---------------------------------------------------------------------------
# Brant test (proportional odds assumption check)
# ---------------------------------------------------------------------------

def brant_test_ordinal(X, y, feature_names, n_classes=5, top_n=None):
    """Approximate Brant test for proportional odds assumption.

    Fits K-1 separate binary logistic models (Y <= k vs Y > k) per feature,
    then computes Wald-type statistic for coefficient equality across splits.

    Returns
    -------
    results : list of dicts
        Each dict has: feature, chi2, p_value, coefs_across_splits
    """
    from sklearn.linear_model import LogisticRegression
    from scipy.stats import chi2

    n, p = X.shape
    results = []

    top_n = top_n or p
    # Only test top_n features by variance
    variances = np.var(X, axis=0)
    top_indices = np.argsort(-variances)[:min(top_n, p)]

    for idx in top_indices:
        coefs = []
        ses = []
        for k in range(n_classes - 1):
            y_bin = (y <= k).astype(int)
            # Only one feature
            X_k = X[:, [idx]]
            try:
                lr = LogisticRegression(penalty=None, max_iter=1000)
                lr.fit(X_k, y_bin)
                coefs.append(lr.coef_[0, 0])
                # Standard error via Hessian approximation
                proba = lr.predict_proba(X_k)
                W = np.diag(proba[:, 0] * proba[:, 1])
                H = X_k.T @ W @ X_k
                if H[0, 0] > 1e-12:
                    ses.append(np.sqrt(1.0 / H[0, 0]))
                else:
                    ses.append(np.nan)
            except Exception:
                coefs.append(np.nan)
                ses.append(np.nan)

        coefs = np.array(coefs)
        ses = np.array(ses)
        valid = np.isfinite(coefs) & np.isfinite(ses) & (ses > 1e-12)

        if valid.sum() < 2:
            results.append({
                'feature': feature_names[idx],
                'chi2': 0.0,
                'df': 0,
                'p_value': 1.0,
                'coefs': coefs,
            })
            continue

        # Inverse-variance weighted mean
        w = 1.0 / ses[valid] ** 2
        pooled = np.sum(w * coefs[valid]) / np.sum(w)

        # Wald statistic
        stat = np.sum(w * (coefs[valid] - pooled) ** 2)
        df = valid.sum() - 1
        if df > 0:
            p_val = 1.0 - chi2.cdf(stat, df)
        else:
            p_val = 1.0

        results.append({
            'feature': feature_names[idx],
            'chi2': stat,
            'df': df,
            'p_value': p_val,
            'coefs': coefs,
        })

    return sorted(results, key=lambda r: r['p_value'])
