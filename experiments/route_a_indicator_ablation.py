"""Exploratory leave-one-indicator-out ablation for Route A.

Each comparison starts with the complete explicit-unavailability indicator set
and removes one indicator. This ranks incremental contributions within this
specific dataset; it is not causal feature importance and is not a selection
procedure for a deployment model.
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.route_a_primary_analysis import build_features, prepare_fold, predict, evaluate


DATA_FILE = Path("StrokeDataRepositoryV3.xlsx")
OUT_FILE = Path("outputs/tables/route_a_indicator_ablation.json")


def main():
    df = pd.read_excel(DATA_FILE)
    outcome_map = {"Home": 0, "Home with Help": 1, "Specialized Care": 2,
                   "Hospice": 3, "Expired": 3}
    y = df.iloc[:, 3].map(outcome_map).to_numpy(dtype=int)
    x, indicators = build_features(df)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=20260801)
    rows = []
    for split, (tr, te) in enumerate(cv.split(x, y), start=1):
        for omitted in [None, *indicators]:
            active = [f for f in indicators if f != omitted]
            xt, xv = prepare_fold(x.iloc[tr], x.iloc[te], active, add_flags=True)
            pred = predict("multinomial_logistic", xt, y[tr], xv)
            rows.append({"split": split, "omitted_indicator": omitted or "none",
                         **evaluate(y[te], pred)})
    metric = pd.DataFrame(rows)
    full = metric.loc[metric.omitted_indicator.eq("none")].set_index("split")["qwk"]
    summary = []
    for omitted, group in metric.groupby("omitted_indicator"):
        values = group.set_index("split")["qwk"].reindex(full.index)
        delta = full - values
        if omitted == "none":
            continue
        summary.append({"omitted_indicator": omitted,
                        "mean_qwk_after_omission": round(float(values.mean()), 4),
                        "mean_qwk_loss_from_omission": round(float(delta.mean()), 4),
                        "min_fold_loss": round(float(delta.min()), 4),
                        "max_fold_loss": round(float(delta.max()), 4)})
    summary.sort(key=lambda row: row["mean_qwk_loss_from_omission"], reverse=True)
    result = {"n": int(len(df)), "n_splits": 25, "model": "multinomial_logistic",
              "endpoint": "four_class_hospice_plus_expired", "fold_metrics": rows, "summary": summary,
              "warning": "Exploratory leave-one-indicator-out ranking; no multiplicity-adjusted inference."}
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved results to {OUT_FILE}")


if __name__ == "__main__":
    main()
