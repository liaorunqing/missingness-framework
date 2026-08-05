"""Exploratory ICD10-availability sensitivity analysis for Route A.

The analysis quantifies how conclusions would move if the final primary ICD10
diagnosis were (incorrectly or correctly) assumed to be available. It is a
bias-boundary exercise, not a clinical deployment model.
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
OUT_FILE = Path("outputs/tables/route_a_icd_sensitivity.json")
C_GRID = [0.03, 0.1, 0.3, 1.0, 3.0]


def main():
    df = pd.read_excel(DATA_FILE)
    y = df.iloc[:, 3].map({"Home": 0, "Home with Help": 1, "Specialized Care": 2,
                            "Hospice": 3, "Expired": 3}).to_numpy(dtype=int)
    feature_sets = {"primary_no_ICD10": build_features(df),
                    "exploratory_with_primary_ICD10": build_features(df, include_primary_diagnosis=True)}
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=20260801)
    rows = []
    for split, (tr, te) in enumerate(outer.split(df, y), start=1):
        for set_name, (x, flags) in feature_sets.items():
            for encoding, use_flags in [("base_imputation", False), ("imputation_plus_flags", True)]:
                inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=20260801 + split)
                scores = []
                for c in C_GRID:
                    inner_scores = []
                    for itr, iva in inner.split(x.iloc[tr], y[tr]):
                        xt, xv = prepare_fold(x.iloc[tr].iloc[itr], x.iloc[tr].iloc[iva], flags, use_flags)
                        model = LogisticRegression(C=c, max_iter=3000).fit(xt, y[tr][itr])
                        inner_scores.append(cohen_kappa_score(y[tr][iva], model.predict(xv), weights="quadratic"))
                    scores.append(float(np.mean(inner_scores)))
                c = C_GRID[int(np.argmax(scores))]
                xt, xv = prepare_fold(x.iloc[tr], x.iloc[te], flags, use_flags)
                model = LogisticRegression(C=c, max_iter=3000).fit(xt, y[tr])
                rows.append({"split": split, "feature_set": set_name, "encoding": encoding, "chosen_C": c,
                             "qwk": float(cohen_kappa_score(y[te], model.predict(xv), weights="quadratic"))})
    result = {"n": int(len(df)), "outer_splits": 25, "inner_splits": 3, "C_grid": C_GRID,
              "warning": "Primary ICD10 is a billing field with unresolved availability time; this result must remain exploratory.",
              "fold_metrics": rows}
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(pd.DataFrame(rows).groupby(["feature_set", "encoding"]).qwk.agg(["mean", "std"]).round(4).to_string())


if __name__ == "__main__":
    main()
