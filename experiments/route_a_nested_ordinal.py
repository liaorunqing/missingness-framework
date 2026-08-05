"""Nested tuning and calibration audit for Route A cumulative-logit models.

Run one 5-fold repeat at a time (``--seed``) to keep every batch inspectable.
The five batch files can later be concatenated without treating folds as
independent observations.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.route_a_primary_analysis import build_features, prepare_fold
from src.baselines import OrdinalL2

DATA_FILE = Path("StrokeDataRepositoryV3.xlsx")
ALPHA_GRID = [0.003, 0.01, 0.03]


def ece(y, proba, bins=10):
    confidence, pred = proba.max(axis=1), proba.argmax(axis=1)
    value = 0.0
    for low, high in zip(np.linspace(0, 1, bins + 1)[:-1], np.linspace(0, 1, bins + 1)[1:]):
        mask = (confidence > low) & (confidence <= high)
        if mask.any():
            value += mask.mean() * abs((pred[mask] == y[mask]).mean() - confidence[mask].mean())
    return float(value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20260801)
    args = parser.parse_args()
    df = pd.read_excel(DATA_FILE)
    y = df.iloc[:, 3].map({"Home": 0, "Home with Help": 1, "Specialized Care": 2,
                            "Hospice": 3, "Expired": 3}).to_numpy(dtype=int)
    x, flags = build_features(df)
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    rows, oof = [], {"base_imputation": [], "imputation_plus_flags": []}
    for split, (tr, te) in enumerate(outer.split(x, y), start=1):
        for encoding, use_flags in [("base_imputation", False), ("imputation_plus_flags", True)]:
            inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=args.seed + split)
            scores = []
            for alpha in ALPHA_GRID:
                fold_scores = []
                for itr, iva in inner.split(x.iloc[tr], y[tr]):
                    xt, xv = prepare_fold(x.iloc[tr].iloc[itr], x.iloc[tr].iloc[iva], flags, use_flags)
                    model = OrdinalL2(alpha=alpha).fit(xt, y[tr][itr])
                    fold_scores.append(cohen_kappa_score(y[tr][iva], model.predict(xv), weights="quadratic"))
                scores.append(float(np.mean(fold_scores)))
            alpha = ALPHA_GRID[int(np.argmax(scores))]
            xt, xv = prepare_fold(x.iloc[tr], x.iloc[te], flags, use_flags)
            model = OrdinalL2(alpha=alpha).fit(xt, y[tr])
            pred, proba = model.predict(xv), model.predict_proba(xv)
            rows.append({"seed": args.seed, "split": split, "encoding": encoding, "chosen_alpha": alpha,
                         "qwk": float(cohen_kappa_score(y[te], pred, weights="quadratic"))})
            oof[encoding].append({"y": y[te].tolist(), "proba": proba.tolist()})
    calibration = {}
    for encoding, parts in oof.items():
        yy = np.concatenate([np.asarray(part["y"]) for part in parts])
        pp = np.vstack([np.asarray(part["proba"]) for part in parts])
        calibration[encoding] = {"multiclass_brier": float(np.mean(np.sum((pp - np.eye(4)[yy]) ** 2, axis=1))),
                                 "ece_confidence": ece(yy, pp)}
    result = {"seed": args.seed, "outer_splits": 5, "inner_splits": 3, "alpha_grid": ALPHA_GRID,
              "fold_metrics": rows, "calibration": calibration,
              "note": "One repeated-CV batch; aggregate across seeds descriptively rather than treating folds as independent."}
    out = Path(f"outputs/tables/route_a_nested_ordinal_seed{args.seed}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"qwk": pd.DataFrame(rows).groupby("encoding").qwk.agg(["mean", "std"]).round(4).to_dict("index"),
                      "calibration": calibration}, indent=2))


if __name__ == "__main__":
    main()
