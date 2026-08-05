"""Nested-CV baseline for a tree with native missing-value routing."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.route_a_primary_analysis import build_features

DATA_FILE = Path("StrokeDataRepositoryV3.xlsx")
GRID = [
    {"max_iter": 100, "learning_rate": 0.05, "max_leaf_nodes": 7, "l2_regularization": 1.0},
    {"max_iter": 200, "learning_rate": 0.05, "max_leaf_nodes": 7, "l2_regularization": 1.0},
    {"max_iter": 200, "learning_rate": 0.05, "max_leaf_nodes": 15, "l2_regularization": 3.0},
]


def ece(y, proba, bins=10):
    confidence, pred = proba.max(axis=1), proba.argmax(axis=1)
    result = 0.0
    for low, high in zip(np.linspace(0, 1, bins + 1)[:-1], np.linspace(0, 1, bins + 1)[1:]):
        mask = (confidence > low) & (confidence <= high)
        if mask.any():
            result += mask.mean() * abs((pred[mask] == y[mask]).mean() - confidence[mask].mean())
    return float(result)


def model(params, seed):
    return HistGradientBoostingClassifier(**params, random_state=seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20260801)
    args = parser.parse_args()
    df = pd.read_excel(DATA_FILE)
    y = df.iloc[:, 3].map({"Home": 0, "Home with Help": 1, "Specialized Care": 2,
                            "Hospice": 3, "Expired": 3}).to_numpy(dtype=int)
    x, _ = build_features(df)
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    rows, oof = [], []
    for split, (tr, te) in enumerate(outer.split(x, y), start=1):
        inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=args.seed + split)
        scores = []
        for params in GRID:
            cv_scores = []
            for itr, iva in inner.split(x.iloc[tr], y[tr]):
                fitted = model(params, args.seed).fit(x.iloc[tr].iloc[itr], y[tr][itr])
                cv_scores.append(cohen_kappa_score(y[tr][iva], fitted.predict(x.iloc[tr].iloc[iva]), weights="quadratic"))
            scores.append(float(np.mean(cv_scores)))
        chosen = GRID[int(np.argmax(scores))]
        fitted = model(chosen, args.seed).fit(x.iloc[tr], y[tr])
        pred, proba = fitted.predict(x.iloc[te]), fitted.predict_proba(x.iloc[te])
        rows.append({"seed": args.seed, "split": split, "chosen_params": chosen,
                     "qwk": float(cohen_kappa_score(y[te], pred, weights="quadratic"))})
        oof.append({"y": y[te], "proba": proba})
    yy = np.concatenate([part["y"] for part in oof])
    pp = np.vstack([part["proba"] for part in oof])
    result = {"seed": args.seed, "outer_splits": 5, "inner_splits": 3, "grid": GRID,
              "fold_metrics": rows,
              "calibration": {"multiclass_brier": float(np.mean(np.sum((pp - np.eye(4)[yy]) ** 2, axis=1))),
                              "ece_confidence": ece(yy, pp)},
              "note": "One repeated-CV batch; raw NaNs are passed directly to HistGradientBoostingClassifier."}
    out = Path(f"outputs/tables/route_a_nested_native_tree_seed{args.seed}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"qwk_mean": round(float(np.mean([r["qwk"] for r in rows])), 4),
                      "qwk_std": round(float(np.std([r["qwk"] for r in rows], ddof=1)), 4),
                      "calibration": result["calibration"]}, indent=2))


if __name__ == "__main__":
    main()
