"""
DCA-SCAD solver for sparse cumulative logit ordinal regression.

Uses the Difference-of-Convex (DC) Algorithm with SCAD penalty.
The non-convex SCAD penalty is decomposed as p_SCAD(w) = g(w) - h(w):

    g(w) = lambda * |w|           (convex)
    h(w) = lambda*|w| - p_SCAD(w)  (convex)

Each DCA iteration solves a convex subproblem via L-BFGS-B:

    min  NLL(w, theta) + lambda * smooth_L1(w) - <xi, w>

where xi = h'(w_k) is the subgradient of h at the current iterate.

Key improvements over the archived version:
1. Monotonic threshold reparameterisation (delta_to_theta) replaces np.sort
2. The convergence theorem applies to the IDEAL exact DCA;
   the actual implementation is a smooth numerical approximation
3. Decreasing epsilon schedule for the smooth L1 approximation
4. Hard thresholding post-convergence for sparse output
"""
import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import Ridge

from .ordinal_model import (
    ordinal_nll, ordinal_predict,
    unpack_params, pack_params,
    init_thresholds, scad_penalty, scad_subgradient,
)


class DCA_SCAD:
    """DC Algorithm with SCAD penalty for sparse ordinal regression.

    Parameters
    ----------
    lam : float
        Regularisation strength lambda.
    gamma : float
        SCAD shape parameter (default 3.7, per Fan & Li 2001).
    max_outer : int
        Maximum DCA outer iterations.
    tol : float
        Convergence tolerance on max coefficient change.
    init : str
        Initialisation method: 'ridge', 'zero', or 'lasso'.
    epsilon_schedule : str
        'geometric' — eps_m = max(1e-12, 1e-4 * 0.5^m)
        'fixed'       — eps = 1e-8
    hard_threshold : bool
        If True, zero out |w_j| < 0.5 * lambda after convergence.
    """

    def __init__(
        self,
        lam=0.01,
        gamma=3.7,
        max_outer=30,
        tol=1e-6,
        init='ridge',
        epsilon_schedule='geometric',
        hard_threshold=True,
    ):
        self.lam = lam
        self.gamma = gamma
        self.max_outer = max_outer
        self.tol = tol
        self.init = init
        self.epsilon_schedule = epsilon_schedule
        self.hard_threshold = hard_threshold

        # Post-fit attributes
        self.coef_ = None
        self.thresholds_ = None
        self.trace_ = None        # SCAD-penalised objective per iteration
        self.n_classes_ = None

    def fit(self, X, y):
        n, p = X.shape
        K = len(np.unique(y))
        self.n_classes_ = K

        # ---- Initialisation ----
        cum = np.clip(np.cumsum(np.bincount(y, minlength=K) / n), 0.01, 0.99)
        theta_init = np.log(cum[:-1] / (1 - cum[:-1]))

        if self.init == 'ridge':
            try:
                ridge = Ridge(alpha=1.0, fit_intercept=False)
                ridge.fit(X, y.astype(float))
                w_init = ridge.coef_.copy()
                if w_init.ndim > 1:
                    w_init = w_init[0]
            except Exception:
                w_init = np.zeros(p)
        elif self.init == 'zero':
            w_init = np.zeros(p)
        elif self.init == 'lasso':
            # Use OrdinalL1 with a small lambda for warm start
            from .baselines import OrdinalL1
            l1 = OrdinalL1(lam=self.lam * 0.1)
            l1.fit(X, y)
            w_init = l1.coef_.copy()
        else:
            w_init = np.zeros(p)

        # Pack into flat param vector (uses delta parameterisation internally)
        params_current = pack_params(w_init, theta_init)
        w_k = w_init.copy()
        theta_k = theta_init.copy()

        self.trace_ = []
        lam, g = self.lam, self.gamma

        # ---- DCA outer loop ----
        for it in range(self.max_outer):
            # Compute SCAD subgradient at current w_k
            xi = scad_subgradient(w_k, lam, g)

            # Smooth L1 epsilon (geometric decay)
            if self.epsilon_schedule == 'geometric':
                eps = max(1e-12, 1e-4 * (0.5 ** it))
            else:
                eps = 1e-8

            # DCA convex subproblem objective
            def subproblem_objective(flat_params):
                w_sp, theta_sp = unpack_params(flat_params, p, K)
                nll = ordinal_nll(flat_params, X, y, K)
                l1_approx = lam * np.sum(np.sqrt(w_sp ** 2 + eps))
                linear_term = -np.dot(xi, w_sp)
                return nll + l1_approx + linear_term

            # Record the TRUE SCAD-penalised objective F(w_k, theta_k) for
            # convergence monitoring.  The DCA subproblem minimises a different
            # (smoothed-L1 + linearised-h) surrogate; monotonic decrease of the
            # true objective is guaranteed by Theorem 1 for exact DCA and is
            # observed empirically here under the smooth numerical approximation.
            F_before = ordinal_nll(params_current, X, y, K) + scad_penalty(w_k, lam, g)
            self.trace_.append(F_before)

            # Solve convex subproblem
            res = minimize(
                subproblem_objective,
                params_current,
                method='L-BFGS-B',
                options={'maxiter': 500, 'ftol': 1e-12},
            )

            w_new, theta_new = unpack_params(res.x, p, K)
            # Check both w and theta for convergence (not just w)
            delta_all = max(np.max(np.abs(w_new - w_k)),
                           np.max(np.abs(theta_new - theta_k)))

            # Update
            w_k = w_new
            theta_k = theta_new
            params_current = pack_params(w_k, theta_k)

            # Convergence check
            if delta_all < self.tol and it > 3:
                break

        # ---- Hard thresholding (post-processing, not part of DCA iteration) ----
        # After convergence, small coefficients that survive due to the smooth
        # L1 approximation are zeroed.  params_current is NOT updated here
        # because predict() reconstructs parameters from coef_ + thresholds_.
        if self.hard_threshold:
            threshold_val = 0.5 * lam
            w_k = np.where(np.abs(w_k) < threshold_val, 0.0, w_k)

        self.coef_ = w_k
        self.thresholds_ = theta_k
        return self

    def predict(self, X):
        if self.coef_ is None:
            raise RuntimeError("Model must be fit() before predict()")
        params = pack_params(self.coef_, self.thresholds_)
        return ordinal_predict(params, X, self.n_classes_)

    @property
    def nnz(self):
        """Number of non-zero coefficients after hard thresholding."""
        return int(np.sum(np.abs(self.coef_) > 1e-4))

    @property
    def selected_features(self):
        """Indices of selected (non-zero) features."""
        return np.where(np.abs(self.coef_) > 1e-4)[0]


# ---------------------------------------------------------------------------
# Lambda selection helper
# ---------------------------------------------------------------------------

def select_lambda(X, y, lam_candidates, n_inner_folds=3, gamma=3.7,
                  metric='qwk', random_state=42):
    """Select best lambda via inner CV.

    Parameters
    ----------
    X : ndarray (n_train, p)
    y : ndarray (n_train,)
    lam_candidates : list of float
    n_inner_folds : int
    gamma : float
    metric : str
        'qwk' or 'mae'
    random_state : int

    Returns
    -------
    best_lam : float
    scores : dict {lam: mean_score}
    """
    from sklearn.model_selection import StratifiedKFold
    from .metrics import quadratic_weighted_kappa

    inner_cv = StratifiedKFold(
        n_splits=n_inner_folds, shuffle=True, random_state=random_state
    )
    scores = {}

    for lam in lam_candidates:
        fold_scores = []
        for tr, va in inner_cv.split(X, y):
            model = DCA_SCAD(lam=lam, gamma=gamma, max_outer=30)
            model.fit(X[tr], y[tr])
            preds = model.predict(X[va])

            if metric == 'qwk':
                fold_scores.append(quadratic_weighted_kappa(y[va], preds))
            elif metric == 'mae':
                fold_scores.append(-np.mean(np.abs(y[va] - preds)))  # negative: higher is better
            else:
                raise ValueError(f"Unknown metric: {metric}")

        scores[lam] = np.mean(fold_scores)

    best_lam = max(scores, key=scores.get)
    return best_lam, scores
