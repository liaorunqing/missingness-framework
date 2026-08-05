"""T0/T1 timing sensitivity analysis for Route A.

T0 simulates ED triage / pre-treatment prediction. T1 simulates early discharge
planning after acute thrombolysis status is known. Primary ICD10 diagnosis,
calendar days in hospital, follow-up, and post-tPA bleeding remain excluded.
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
OUT_FILE = Path("outputs/tables/route_a_timing_sensitivity.json")
C_GRID = [0.03, 0.1, 0.3, 1.0, 3.0]


def fit_qwk(xtr, ytr, xte, yte, c):
    model = LogisticRegression(C=c, max_iter=3000)
    model.fit(xtr, ytr)
    return cohen_kappa_score(yte, model.predict(xte), weights="quadratic")


def main():
    df = pd.read_excel(DATA_FILE)
    y = df.iloc[:, 3].map({"Home": 0, "Home with Help": 1, "Specialized Care": 2,
                            "Hospice": 3, "Expired": 3}).to_numpy(dtype=int)
    feature_sets = {"T0_pre_treatment": build_features(df, include_tpa_administered=False),
                    "T1_post_acute_treatment": build_features(df, include_tpa_administered=True)}
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=20260801)
    rows = []
    for split, (tr, te) in enumerate(outer.split(df, y), start=1):
        for window, (x, flags) in feature_sets.items():
            for encoding, use_flags in [("base_imputation", False), ("imputation_plus_flags", True)]:
                inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=20260801 + split)
                means = []
                for c in C_GRID:
                    scores = []
                    for itr, iva in inner.split(x.iloc[tr], y[tr]):
                        xt, xv = prepare_fold(x.iloc[tr].iloc[itr], x.iloc[tr].iloc[iva], flags, use_flags)
                        scores.append(fit_qwk(xt, y[tr][itr], xv, y[tr][iva], c))
                    means.append(float(np.mean(scores)))
                chosen = C_GRID[int(np.argmax(means))]
                xt, xv = prepare_fold(x.iloc[tr], x.iloc[te], flags, use_flags)
                rows.append({"split": split, "time_window": window, "encoding": encoding,
                             "chosen_C": chosen, "qwk": fit_qwk(xt, y[tr], xv, y[te], chosen)})
    result = {"n": int(len(df)), "outer_splits": 25, "inner_splits": 3, "C_grid": C_GRID,
              "definition": {"T0_pre_treatment": "Excludes actual tPA administration.",
                             "T1_post_acute_treatment": "Adds actual tPA administration; still excludes post-treatment bleeding and final ICD10 diagnosis."},
              "fold_metrics": rows}
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps(result, indent=2), encoding="utf-8")
    summary = pd.DataFrame(rows).groupby(["time_window", "encoding"])["qwk"].agg(["mean", "std"]).round(4)
    print(summary.to_string())


if __name__ == "__main__":
    main()
