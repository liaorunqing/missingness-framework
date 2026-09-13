"""Class-weighted sensitivity analysis for the four-category T0 endpoint.

This analysis repeats the paired nested multinomial comparison with
``class_weight='balanced'``.  It addresses whether the availability-state
contrast is an artefact of fitting an unweighted classifier to the imbalanced
discharge categories.  The design matrix, outer partitions, inner C grid, and
median-imputation pipeline match the primary analysis.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, f1_score, mean_absolute_error, recall_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.route_a_primary_analysis import build_features, prepare_fold


ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "StrokeDataRepositoryV3.xlsx"
OUT_FILE = ROOT / "outputs" / "tables" / "major_revision" / "class_weight_sensitivity.csv"
OUT_JSON = ROOT / "outputs" / "tables" / "route_a_class_weight_sensitivity.json"
SEED = 20260801
C_GRID = (0.03, 0.1, 0.3, 1.0, 3.0)


def fit_predict(xtr, ytr, xte, c):
    model = LogisticRegression(
        C=c, max_iter=3000, solver="lbfgs", class_weight="balanced"
    ).fit(xtr, ytr)
    return model.predict(xte)


def main() -> None:
    data = pd.read_excel(DATA_FILE)
    y = data.iloc[:, 3].map(
        {"Home": 0, "Home with Help": 1, "Specialized Care": 2, "Hospice": 3, "Expired": 3}
    ).to_numpy(dtype=int)
    x, flags = build_features(data)
    outer = list(
        RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED).split(x, y)
    )
    rows = []
    for split_id, (tr, te) in enumerate(outer, start=1):
        for encoding, add_flags in (("base", False), ("flags", True)):
            inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED + split_id)
            scores = []
            for c in C_GRID:
                inner_scores = []
                for itr, iva in inner.split(x.iloc[tr], y[tr]):
                    xtr, xva = prepare_fold(
                        x.iloc[tr].iloc[itr], x.iloc[tr].iloc[iva], flags, add_flags
                    )
                    pred = fit_predict(xtr, y[tr][itr], xva, c)
                    inner_scores.append(cohen_kappa_score(y[tr][iva], pred, weights="quadratic"))
                scores.append(float(np.mean(inner_scores)))
            chosen_c = C_GRID[int(np.argmax(scores))]
            xtr, xte = prepare_fold(x.iloc[tr], x.iloc[te], flags, add_flags)
            pred = fit_predict(xtr, y[tr], xte, chosen_c)
            recalls = recall_score(y[te], pred, labels=np.arange(4), average=None, zero_division=0)
            rows.append(
                {
                    "split": split_id,
                    "encoding": encoding,
                    "chosen_C": chosen_c,
                    "qwk": cohen_kappa_score(y[te], pred, weights="quadratic"),
                    "macro_f1": f1_score(y[te], pred, average="macro", zero_division=0),
                    "ordinal_mae": mean_absolute_error(y[te], pred),
                    **{f"recall_class_{i}": value for i, value in enumerate(recalls)},
                }
            )

    frame = pd.DataFrame(rows)
    pivot = frame.pivot(index="split", columns="encoding", values="qwk")
    delta = pivot["flags"] - pivot["base"]
    summary = {
        "n": len(y),
        "outer_splits": len(outer),
        "class_weight": "balanced",
        "base_qwk_mean": float(pivot["base"].mean()),
        "flags_qwk_mean": float(pivot["flags"].mean()),
        "delta_qwk_mean": float(delta.mean()),
        "positive_splits": int((delta > 0).sum()),
        "base_macro_f1_mean": float(frame.loc[frame.encoding == "base", "macro_f1"].mean()),
        "flags_macro_f1_mean": float(frame.loc[frame.encoding == "flags", "macro_f1"].mean()),
        "base_ordinal_mae_mean": float(frame.loc[frame.encoding == "base", "ordinal_mae"].mean()),
        "flags_ordinal_mae_mean": float(frame.loc[frame.encoding == "flags", "ordinal_mae"].mean()),
        "mean_class_recall": {
            encoding: [
                float(frame.loc[frame.encoding == encoding, f"recall_class_{i}"].mean())
                for i in range(4)
            ]
            for encoding in ("base", "flags")
        },
    }
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT_FILE, index=False)
    OUT_JSON.write_text(json.dumps({"summary": summary, "fold_metrics": rows}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
