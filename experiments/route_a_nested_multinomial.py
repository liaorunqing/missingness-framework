"""Nested-CV and probability audit for Route A multinomial baseline.

This is a robustness check for the fixed-C exploratory analysis. C is selected
inside each outer training partition; outer-fold probabilities are retained for
calibration summaries. It does not claim external validation.
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.route_a_primary_analysis import build_features, prepare_fold

DATA_FILE = Path("StrokeDataRepositoryV3.xlsx")
OUT_FILE = Path("outputs/tables/route_a_nested_multinomial.json")
C_GRID = [0.03, 0.1, 0.3, 1.0, 3.0]


def ece(y, proba, bins=10):
    confidence = proba.max(axis=1)
    correct = (proba.argmax(axis=1) == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    value = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (confidence > low) & (confidence <= high)
        if mask.any():
            value += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(value)


def fit_predict(xtr, ytr, xte, c):
    model = LogisticRegression(C=c, max_iter=3000)
    model.fit(xtr, ytr)
    return model.predict(xte), model.predict_proba(xte)


def main():
    df = pd.read_excel(DATA_FILE)
    y = df.iloc[:, 3].map({"Home": 0, "Home with Help": 1, "Specialized Care": 2,
                            "Hospice": 3, "Expired": 3}).to_numpy(dtype=int)
    x, flags = build_features(df)
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=20260801)
    rows, oof = [], {"base_imputation": [], "imputation_plus_flags": []}
    for split, (tr, te) in enumerate(outer.split(x, y), start=1):
        for encoding, use_flags in [("base_imputation", False), ("imputation_plus_flags", True)]:
            inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=20260801 + split)
            candidate_scores = []
            for c in C_GRID:
                scores = []
                for itr, iva in inner.split(x.iloc[tr], y[tr]):
                    xt, xv = prepare_fold(x.iloc[tr].iloc[itr], x.iloc[tr].iloc[iva], flags, use_flags)
                    pred, _ = fit_predict(xt, y[tr][itr], xv, c)
                    scores.append(cohen_kappa_score(y[tr][iva], pred, weights="quadratic"))
                candidate_scores.append(float(np.mean(scores)))
            chosen_c = C_GRID[int(np.argmax(candidate_scores))]
            xt, xv = prepare_fold(x.iloc[tr], x.iloc[te], flags, use_flags)
            pred, proba = fit_predict(xt, y[tr], xv, chosen_c)
            rows.append({"split": split, "encoding": encoding, "chosen_C": chosen_c,
                         "qwk": float(cohen_kappa_score(y[te], pred, weights="quadratic"))})
            oof[encoding].append({"y": y[te].tolist(), "proba": proba.tolist()})

    calibration = {}
    for encoding, partitions in oof.items():
        yy = np.concatenate([np.asarray(part["y"]) for part in partitions])
        pp = np.vstack([np.asarray(part["proba"]) for part in partitions])
        onehot = np.eye(4)[yy]
        calibration[encoding] = {
            "multiclass_brier": float(np.mean(np.sum((pp - onehot) ** 2, axis=1))),
            "ece_confidence": ece(yy, pp),
            "note": "Aggregates correlated repeated outer-fold predictions; descriptive calibration summary only."
        }
    result = {"n": int(len(df)), "outer_splits": 25, "inner_splits": 3, "C_grid": C_GRID,
              "fold_metrics": rows, "calibration": calibration}
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps(result, indent=2), encoding="utf-8")
    summary = pd.DataFrame(rows).groupby("encoding")["qwk"].agg(["mean", "std"]).round(4).to_dict("index")
    print(json.dumps({"qwk": summary, "calibration": calibration}, indent=2))


if __name__ == "__main__":
    main()
