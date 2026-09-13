"""Major-revision experiments for the availability-state manuscript.

The script adds four reviewer-requested analyses without changing the locked
T0 feature semantics:

1. matched availability-indicator contrasts under median, KNN, and iterative
   imputation using repeated nested cross-validation;
2. matched contrasts for a non-regression histogram-gradient-boosting learner,
   both after median imputation and with native NaN routing;
3. an exploratory decision-curve analysis for the prespecified binary action
   target specialised care/hospice/death versus home/home help; and
4. a synthetic documentation-loss stress test that masks observed candidate
   fields only in outer-test partitions.

All imputers, scalers, and hyperparameters are fitted or selected exclusively
inside the corresponding training data. Repeated outer folds overlap and are
therefore summarised descriptively rather than treated as independent cohorts.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import BayesianRidge, LogisticRegression
from sklearn.metrics import (
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.route_a_primary_analysis import build_features


ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "StrokeDataRepositoryV3.xlsx"
OUT_JSON = ROOT / "outputs" / "tables" / "route_a_major_revision_experiments.json"
OUT_DIR = ROOT / "outputs" / "tables" / "major_revision"
SEED = 20260801
C_GRID = [0.03, 0.1, 0.3, 1.0, 3.0]
TREE_GRID = [
    {"max_iter": 100, "learning_rate": 0.05, "max_leaf_nodes": 7, "l2_regularization": 1.0},
    {"max_iter": 200, "learning_rate": 0.05, "max_leaf_nodes": 7, "l2_regularization": 1.0},
    {"max_iter": 200, "learning_rate": 0.05, "max_leaf_nodes": 15, "l2_regularization": 3.0},
]
IMPUTERS = ("median", "knn5", "iterative")
ENCODINGS = (("base", False), ("flags", True))
SHIFT_RATES = (0.05, 0.10, 0.20)
SHIFT_DRAWS = 10


def make_imputer(name: str):
    if name == "median":
        return SimpleImputer(strategy="median")
    if name == "knn5":
        return KNNImputer(n_neighbors=5, weights="uniform")
    if name == "iterative":
        return IterativeImputer(
            estimator=BayesianRidge(),
            max_iter=10,
            initial_strategy="median",
            sample_posterior=False,
            random_state=SEED,
            skip_complete=True,
        )
    raise ValueError(f"Unknown imputer: {name}")


class PairedPreprocessor:
    """Fit one imputer and separate base/augmented scalers on training data."""

    def __init__(self, imputer_name: str, flag_candidates: list[str], scale: bool = True):
        self.imputer_name = imputer_name
        self.flag_candidates = flag_candidates
        self.scale = scale
        self.imputer = make_imputer(imputer_name)
        self.scalers: dict[str, StandardScaler] = {}

    def _augment(self, values: np.ndarray, raw: pd.DataFrame, use_flags: bool) -> np.ndarray:
        if not use_flags:
            return values
        flags = raw[self.flag_candidates].isna().astype(float).to_numpy()
        return np.column_stack([values, flags])

    def fit(self, raw: pd.DataFrame):
        values = self.imputer.fit_transform(raw)
        if self.scale:
            for label, use_flags in ENCODINGS:
                matrix = self._augment(values, raw, use_flags)
                self.scalers[label] = StandardScaler().fit(matrix)
        return self

    def transform(self, raw: pd.DataFrame, use_flags: bool) -> np.ndarray:
        values = self.imputer.transform(raw)
        matrix = self._augment(values, raw, use_flags)
        if self.scale:
            matrix = self.scalers["flags" if use_flags else "base"].transform(matrix)
        return matrix


def ece_confidence(y: np.ndarray, proba: np.ndarray, bins: int = 10) -> float:
    confidence = proba.max(axis=1)
    correct = (proba.argmax(axis=1) == y).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    result = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (confidence > low) & (confidence <= high)
        if mask.any():
            result += float(mask.mean() * abs(correct[mask].mean() - confidence[mask].mean()))
    return result


def metrics(y: np.ndarray, pred: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    onehot = np.eye(4)[y]
    return {
        "qwk": float(cohen_kappa_score(y, pred, weights="quadratic")),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "ordinal_mae": float(mean_absolute_error(y, pred)),
        "multiclass_brier": float(np.mean(np.sum((proba - onehot) ** 2, axis=1))),
        "log_loss": float(log_loss(y, proba, labels=np.arange(4))),
        "ece_confidence": ece_confidence(y, proba),
    }


def fit_logistic(xtr: np.ndarray, ytr: np.ndarray, c: float) -> LogisticRegression:
    return LogisticRegression(C=c, max_iter=3000, solver="lbfgs").fit(xtr, ytr)


def tune_logistic(
    x: pd.DataFrame,
    y: np.ndarray,
    outer_train: np.ndarray,
    flags: list[str],
    imputer_name: str,
    split_id: int,
) -> tuple[dict[str, float], dict[str, list[float]]]:
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED + split_id)
    prepared = []
    for itr_local, iva_local in inner.split(x.iloc[outer_train], y[outer_train]):
        itr, iva = outer_train[itr_local], outer_train[iva_local]
        prep = PairedPreprocessor(imputer_name, flags, scale=True).fit(x.iloc[itr])
        prepared.append(
            {
                "ytr": y[itr],
                "yva": y[iva],
                "base_tr": prep.transform(x.iloc[itr], False),
                "base_va": prep.transform(x.iloc[iva], False),
                "flags_tr": prep.transform(x.iloc[itr], True),
                "flags_va": prep.transform(x.iloc[iva], True),
            }
        )
    chosen, all_scores = {}, {}
    for label, _ in ENCODINGS:
        candidate_scores = []
        for c in C_GRID:
            fold_scores = []
            for part in prepared:
                fitted = fit_logistic(part[f"{label}_tr"], part["ytr"], c)
                pred = fitted.predict(part[f"{label}_va"])
                fold_scores.append(cohen_kappa_score(part["yva"], pred, weights="quadratic"))
            candidate_scores.append(float(np.mean(fold_scores)))
        chosen[label] = C_GRID[int(np.argmax(candidate_scores))]
        all_scores[label] = candidate_scores
    return chosen, all_scores


def summarise_paired(frame: pd.DataFrame, group_cols: list[str]) -> list[dict]:
    rows = []
    for keys, group in frame.groupby(group_cols, sort=False):
        keys = (keys,) if not isinstance(keys, tuple) else keys
        pivot = group.pivot(index="split", columns="encoding", values="qwk")
        delta = pivot["flags"] - pivot["base"]
        row = {name: value for name, value in zip(group_cols, keys)}
        row.update(
            {
                "base_qwk_mean": float(pivot["base"].mean()),
                "flags_qwk_mean": float(pivot["flags"].mean()),
                "delta_qwk_mean": float(delta.mean()),
                "delta_qwk_median": float(delta.median()),
                "delta_qwk_q1": float(delta.quantile(0.25)),
                "delta_qwk_q3": float(delta.quantile(0.75)),
                "delta_qwk_min": float(delta.min()),
                "delta_qwk_max": float(delta.max()),
                "positive_splits": int((delta > 0).sum()),
                "n_splits": int(len(delta)),
            }
        )
        for metric_name in ("macro_f1", "ordinal_mae", "multiclass_brier", "log_loss", "ece_confidence"):
            metric_pivot = group.pivot(index="split", columns="encoding", values=metric_name)
            row[f"base_{metric_name}_mean"] = float(metric_pivot["base"].mean())
            row[f"flags_{metric_name}_mean"] = float(metric_pivot["flags"].mean())
            row[f"delta_{metric_name}_mean"] = float((metric_pivot["flags"] - metric_pivot["base"]).mean())
        rows.append(row)
    return rows


def aggregate_oof(
    y: np.ndarray,
    probability_sums: dict[str, np.ndarray],
    counts: dict[str, np.ndarray],
) -> dict:
    result = {}
    for encoding in ("base", "flags"):
        averaged = probability_sums[encoding] / counts[encoding][:, None]
        pred = averaged.argmax(axis=1)
        class_recall = recall_score(y, pred, labels=np.arange(4), average=None, zero_division=0)
        class_f1 = f1_score(y, pred, labels=np.arange(4), average=None, zero_division=0)
        result[encoding] = {
            "metrics": metrics(y, pred, averaged),
            "class_recall": class_recall.tolist(),
            "class_f1": class_f1.tolist(),
            "confusion_matrix": confusion_matrix(y, pred, labels=np.arange(4)).tolist(),
            "probabilities": averaged,
        }
    return result


def decision_curve(y_binary: np.ndarray, risk: np.ndarray, thresholds: np.ndarray) -> list[dict]:
    n = len(y_binary)
    rows = []
    for threshold in thresholds:
        positive = risk >= threshold
        tp = int(np.sum(positive & (y_binary == 1)))
        fp = int(np.sum(positive & (y_binary == 0)))
        weight = threshold / (1.0 - threshold)
        rows.append(
            {
                "threshold": float(threshold),
                "net_benefit": float(tp / n - fp / n * weight),
                "true_positives": tp,
                "false_positives": fp,
            }
        )
    return rows


def run_logistic_and_shift(
    x: pd.DataFrame,
    y: np.ndarray,
    flags: list[str],
    outer_splits: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[dict, dict, dict]:
    fold_rows = []
    tuning_rows = []
    shift_rows = []
    probability_sums = {label: np.zeros((len(y), 4), dtype=float) for label, _ in ENCODINGS}
    counts = {label: np.zeros(len(y), dtype=int) for label, _ in ENCODINGS}

    for split_id, (tr, te) in enumerate(outer_splits, start=1):
        print(f"[logistic] outer split {split_id}/{len(outer_splits)}", flush=True)
        median_models = {}
        median_prep = None
        median_chosen = None
        for imputer_name in IMPUTERS:
            chosen, score_grid = tune_logistic(x, y, tr, flags, imputer_name, split_id)
            prep = PairedPreprocessor(imputer_name, flags, scale=True).fit(x.iloc[tr])
            for encoding, use_flags in ENCODINGS:
                xtr = prep.transform(x.iloc[tr], use_flags)
                xte = prep.transform(x.iloc[te], use_flags)
                fitted = fit_logistic(xtr, y[tr], chosen[encoding])
                pred, proba = fitted.predict(xte), fitted.predict_proba(xte)
                fold_rows.append(
                    {
                        "split": split_id,
                        "imputer": imputer_name,
                        "encoding": encoding,
                        "chosen_C": chosen[encoding],
                        **metrics(y[te], pred, proba),
                    }
                )
                tuning_rows.append(
                    {
                        "split": split_id,
                        "imputer": imputer_name,
                        "encoding": encoding,
                        "chosen_C": chosen[encoding],
                        "mean_inner_qwk_by_C": score_grid[encoding],
                    }
                )
                if imputer_name == "median":
                    probability_sums[encoding][te] += proba
                    counts[encoding][te] += 1
                    median_models[encoding] = fitted
            if imputer_name == "median":
                median_prep = prep
                median_chosen = chosen

        assert median_prep is not None and median_chosen is not None
        observed = ~x.iloc[te][flags].isna().to_numpy()
        for rate_index, rate in enumerate(SHIFT_RATES):
            for draw in range(SHIFT_DRAWS):
                rng = np.random.default_rng(SEED + split_id * 10000 + rate_index * 100 + draw)
                mask = observed & (rng.random(observed.shape) < rate)
                shifted = x.iloc[te].copy()
                shifted.loc[:, flags] = shifted.loc[:, flags].mask(mask)
                for encoding, use_flags in ENCODINGS:
                    x_shift = median_prep.transform(shifted, use_flags)
                    fitted = median_models[encoding]
                    pred, proba = fitted.predict(x_shift), fitted.predict_proba(x_shift)
                    shift_rows.append(
                        {
                            "split": split_id,
                            "shift_rate": rate,
                            "draw": draw + 1,
                            "encoding": encoding,
                            "newly_masked_cells": int(mask.sum()),
                            **metrics(y[te], pred, proba),
                        }
                    )

    fold_frame = pd.DataFrame(fold_rows)
    shift_frame = pd.DataFrame(shift_rows)
    logistic_result = {
        "fold_metrics": fold_rows,
        "tuning": tuning_rows,
        "paired_summary": summarise_paired(fold_frame, ["imputer"]),
    }
    oof = aggregate_oof(y, probability_sums, counts)
    thresholds = np.round(np.arange(0.10, 0.61, 0.05), 2)
    y_action = (y >= 2).astype(int)
    prevalence = float(y_action.mean())
    dca = {}
    for encoding in ("base", "flags"):
        risk = oof[encoding]["probabilities"][:, 2:].sum(axis=1)
        dca[encoding] = decision_curve(y_action, risk, thresholds)
        oof[encoding]["binary_action_auc"] = float(roc_auc_score(y_action, risk))
        del oof[encoding]["probabilities"]
    treat_all = [
        {
            "threshold": float(t),
            "net_benefit": float(prevalence - (1.0 - prevalence) * t / (1.0 - t)),
        }
        for t in thresholds
    ]
    dca_delta = [
        {
            "threshold": float(t),
            "flags_minus_base": float(f["net_benefit"] - b["net_benefit"]),
        }
        for t, b, f in zip(thresholds, dca["base"], dca["flags"])
    ]
    clinical_result = {
        "action_endpoint": "class >= 2: specialised care, hospice, or expired versus home/home help",
        "n_positive": int(y_action.sum()),
        "n_total": int(len(y_action)),
        "prevalence": prevalence,
        "probability_aggregation": "Each encounter's five repeated out-of-fold predictions were averaged before evaluation.",
        "oof_summary": oof,
        "thresholds": thresholds.tolist(),
        "decision_curve": {**dca, "treat_all": treat_all, "treat_none": 0.0, "delta": dca_delta},
        "interpretation_boundary": "Exploratory internal decision-curve analysis; no clinical action or utility threshold was prespecified in the source study.",
    }

    shift_split_means = (
        shift_frame.groupby(["shift_rate", "split", "encoding"], as_index=False)
        [["qwk", "macro_f1", "ordinal_mae", "multiclass_brier", "log_loss", "ece_confidence"]]
        .mean()
    )
    shift_summary = summarise_paired(shift_split_means, ["shift_rate"])
    shift_result = {
        "definition": "Observed cells in the nine candidate availability fields were independently masked only in each outer-test partition; training data and outcomes were unchanged.",
        "rates": list(SHIFT_RATES),
        "draws_per_outer_split": SHIFT_DRAWS,
        "raw_draw_metrics": shift_rows,
        "split_mean_metrics": shift_split_means.to_dict("records"),
        "paired_summary": shift_summary,
        "interpretation_boundary": "Synthetic documentation-loss stress test, not an external validation or a realistic model of any named hospital workflow.",
    }
    return logistic_result, clinical_result, shift_result


def native_matrix(raw: pd.DataFrame, flags: list[str], use_flags: bool) -> pd.DataFrame:
    if not use_flags:
        return raw.copy()
    extra = raw[flags].isna().astype(float).copy()
    extra.columns = [f"{column}__unavailable" for column in flags]
    return pd.concat([raw.reset_index(drop=True), extra.reset_index(drop=True)], axis=1)


def make_tree(params: dict, seed: int) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(**params, random_state=seed)


def run_tree(
    x: pd.DataFrame,
    y: np.ndarray,
    flags: list[str],
    outer_splits: list[tuple[np.ndarray, np.ndarray]],
) -> dict:
    rows, tuning = [], []
    arms = (
        ("median", "base", False),
        ("median", "flags", True),
        ("native_nan", "base", False),
        ("native_nan", "flags", True),
    )
    for split_id, (tr, te) in enumerate(outer_splits, start=1):
        print(f"[tree] outer split {split_id}/{len(outer_splits)}", flush=True)
        inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED + split_id)
        for missingness_method, encoding, use_flags in arms:
            candidate_scores = []
            for params in TREE_GRID:
                fold_scores = []
                for itr_local, iva_local in inner.split(x.iloc[tr], y[tr]):
                    itr, iva = tr[itr_local], tr[iva_local]
                    if missingness_method == "median":
                        prep = PairedPreprocessor("median", flags, scale=False).fit(x.iloc[itr])
                        xtr = prep.transform(x.iloc[itr], use_flags)
                        xva = prep.transform(x.iloc[iva], use_flags)
                    else:
                        xtr = native_matrix(x.iloc[itr], flags, use_flags)
                        xva = native_matrix(x.iloc[iva], flags, use_flags)
                    fitted = make_tree(params, SEED + split_id).fit(xtr, y[itr])
                    fold_scores.append(cohen_kappa_score(y[iva], fitted.predict(xva), weights="quadratic"))
                candidate_scores.append(float(np.mean(fold_scores)))
            chosen_index = int(np.argmax(candidate_scores))
            chosen = TREE_GRID[chosen_index]
            if missingness_method == "median":
                prep = PairedPreprocessor("median", flags, scale=False).fit(x.iloc[tr])
                xtr = prep.transform(x.iloc[tr], use_flags)
                xte = prep.transform(x.iloc[te], use_flags)
            else:
                xtr = native_matrix(x.iloc[tr], flags, use_flags)
                xte = native_matrix(x.iloc[te], flags, use_flags)
            fitted = make_tree(chosen, SEED + split_id).fit(xtr, y[tr])
            pred, proba = fitted.predict(xte), fitted.predict_proba(xte)
            rows.append(
                {
                    "split": split_id,
                    "missingness_method": missingness_method,
                    "encoding": encoding,
                    "chosen_config": chosen_index + 1,
                    **metrics(y[te], pred, proba),
                }
            )
            tuning.append(
                {
                    "split": split_id,
                    "missingness_method": missingness_method,
                    "encoding": encoding,
                    "chosen_config": chosen_index + 1,
                    "mean_inner_qwk_by_config": candidate_scores,
                }
            )
    frame = pd.DataFrame(rows)
    return {
        "model": "HistGradientBoostingClassifier",
        "fold_metrics": rows,
        "tuning": tuning,
        "paired_summary": summarise_paired(frame, ["missingness_method"]),
    }


def write_tables(result: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(result["logistic_imputation"]["fold_metrics"]).to_csv(
        OUT_DIR / "logistic_imputation_fold_metrics.csv", index=False
    )
    pd.DataFrame(result["logistic_imputation"]["paired_summary"]).to_csv(
        OUT_DIR / "logistic_imputation_summary.csv", index=False
    )
    if result["tree_model"] is not None:
        pd.DataFrame(result["tree_model"]["fold_metrics"]).to_csv(
            OUT_DIR / "tree_fold_metrics.csv", index=False
        )
        pd.DataFrame(result["tree_model"]["paired_summary"]).to_csv(
            OUT_DIR / "tree_summary.csv", index=False
        )
    pd.DataFrame(result["documentation_shift"]["split_mean_metrics"]).to_csv(
        OUT_DIR / "documentation_shift_split_metrics.csv", index=False
    )
    pd.DataFrame(result["documentation_shift"]["paired_summary"]).to_csv(
        OUT_DIR / "documentation_shift_summary.csv", index=False
    )
    dca_rows = []
    for arm in ("base", "flags", "treat_all"):
        for row in result["clinical_utility"]["decision_curve"][arm]:
            dca_rows.append({"strategy": arm, **row})
    pd.DataFrame(dca_rows).to_csv(OUT_DIR / "decision_curve.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--skip-tree", action="store_true")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    df = pd.read_excel(DATA_FILE)
    y = df.iloc[:, 3].map(
        {"Home": 0, "Home with Help": 1, "Specialized Care": 2, "Hospice": 3, "Expired": 3}
    ).to_numpy(dtype=int)
    x, flags = build_features(df)
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=args.repeats, random_state=SEED)
    outer_splits = list(outer.split(x, y))

    logistic_result, clinical_result, shift_result = run_logistic_and_shift(x, y, flags, outer_splits)
    tree_result = None if args.skip_tree else run_tree(x, y, flags, outer_splits)
    result = {
        "analysis": "major revision reviewer-requested robustness experiments",
        "n_encounters": int(len(y)),
        "outcome_counts": {str(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))},
        "independent_unit": "encounter record; patient-level independence cannot be verified because no patient identifier is available",
        "outer_scheme": {"folds": 5, "repeats": args.repeats, "splits": len(outer_splits), "seed": SEED},
        "inner_scheme": {"folds": 3, "selection_metric": "quadratic weighted kappa"},
        "indicator_fields": flags,
        "logistic_imputation": logistic_result,
        "tree_model": tree_result,
        "clinical_utility": clinical_result,
        "documentation_shift": shift_result,
        "statistical_note": "Outer splits overlap. Fold distributions and direction counts are descriptive and are not treated as independent-sample inference.",
        "software": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }
    import sklearn

    result["software"]["scikit_learn"] = sklearn.__version__
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_tables(result)
    concise = {
        "logistic": logistic_result["paired_summary"],
        "tree": None if tree_result is None else tree_result["paired_summary"],
        "clinical": {
            "n_positive": clinical_result["n_positive"],
            "prevalence": clinical_result["prevalence"],
            "base_auc": clinical_result["oof_summary"]["base"]["binary_action_auc"],
            "flags_auc": clinical_result["oof_summary"]["flags"]["binary_action_auc"],
        },
        "shift": shift_result["paired_summary"],
    }
    print(json.dumps(concise, indent=2), flush=True)
    print(f"Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
