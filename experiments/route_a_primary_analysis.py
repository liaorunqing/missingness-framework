"""Route A primary analysis: incremental value of explicit unavailability flags.

The primary analysis deliberately excludes calendar days in hospital, follow-up,
bleeding after tPA, encounter-history summaries, and primary ICD10 diagnosis.
It compares otherwise identical median-imputed feature sets with and without
flags for explicit `not avail` / `Unknown` values.  Results are internal
validation estimates, not evidence of external validity or causal effects.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, f1_score, mean_absolute_error
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.baselines import OrdinalL2


DATA_FILE = Path("StrokeDataRepositoryV3.xlsx")
OUT_FILE = Path("outputs/tables/route_a_primary_results.json")

# Source-defined category vocabularies are fixed before resampling.  This keeps
# the design matrix schema independent of which categories happen to occur in a
# particular analysis or validation partition.
NOMINAL_CATEGORIES = {
    "Race": ["Asian", "Black", "Hispanic", "Indigenous", "Other", "White"],
    "Insurance": ["A", "C", "M", "O"],
    "County": ["Cayuga", "Cortland", "Cortland/Tompkins", "Madison", "Oneida", "Onondaga", "Oswego"],
}


def build_features(df: pd.DataFrame, include_tpa_administered: bool = False,
                   include_primary_diagnosis: bool = False) -> tuple[pd.DataFrame, list[str]]:
    """Construct a locked, pre-disposition feature set and flag candidates."""
    x = pd.DataFrame(index=df.index)
    x["Age"] = pd.to_numeric(df["Age"], errors="coerce")
    x["Sex_M"] = df["Sex"].astype(str).str.strip().eq("M").astype(float)
    x["PCP_listed"] = ~df.iloc[:, 8].astype(str).str.strip().eq("No")
    x["PCP_listed"] = x["PCP_listed"].astype(float)
    x["Underserved"] = ~df.iloc[:, 29].astype(str).str.strip().str.startswith("No")
    x["Underserved"] = x["Underserved"].astype(float)
    x["Previous_stroke"] = df.iloc[:, 27].astype(str).str.strip().str.lower().eq("yes").astype(float)
    x["Drug_panel_positive"] = df.iloc[:, 31].astype(str).str.strip().str.lower().eq("yes").astype(float)

    # Nominal administrative/demographic fields are encoded against locked,
    # source-defined vocabularies rather than categories discovered from the
    # complete analysis sample.
    for column, prefix in [(df["Race"], "Race"), (df.iloc[:, 7], "Insurance"), (df["County"], "County")]:
        values = column.astype(str).str.strip()
        categorical = pd.Categorical(values, categories=NOMINAL_CATEGORIES[prefix])
        dummies = pd.get_dummies(categorical, prefix=prefix, dtype=float)
        dummies.index = df.index
        x = pd.concat([x, dummies], axis=1)

    # Candidate early clinical fields. Sentinel strings become NaN and are imputed inside
    # each train fold. The flag candidates retain their original missingness mask.
    lkw_map = {"less than 3 hours": 0, "3 to 6 Hours": 1, "6 to 12 hours": 2,
               "12-24 hours": 3, "greater than 24 hours": 4, "Unknown": np.nan}
    tpa_map = {"Yes": 1, "No": 0, "Unknown": np.nan}
    smoke_map = {"No": 0, "Former": 1, "Yes": 2, "not avail": np.nan}
    troponin_map = {"N": 0, "H": 1, "not avail": np.nan}

    x["Last_known_well"] = df.iloc[:, 9].astype(str).str.strip().map(lkw_map)
    x["tPA_eligibility"] = df.iloc[:, 10].astype(str).str.strip().map(tpa_map)
    x["Systolic"] = pd.to_numeric(df.iloc[:, 12], errors="coerce")
    x["Glucose"] = pd.to_numeric(df.iloc[:, 14], errors="coerce")
    x["LDL"] = pd.to_numeric(df.iloc[:, 16], errors="coerce")
    a1c = df.iloc[:, 18].astype(str).str.strip().str.replace("<", "", regex=False)
    x["HbA1c"] = pd.to_numeric(a1c.str.replace(">", "", regex=False), errors="coerce")
    x["Troponin"] = df.iloc[:, 20].astype(str).str.strip().map(troponin_map)
    x["Smoking"] = df.iloc[:, 21].astype(str).str.strip().map(smoke_map)
    x["NIHSS"] = pd.to_numeric(df.iloc[:, 32], errors="coerce")
    if include_tpa_administered:
        # T1 feature only: whether acute thrombolysis had already been administered.
        # We do not include post-tPA bleeding, which is outcome-adjacent.
        x["tPA_administered"] = df.iloc[:, 33].astype(str).str.strip().str.startswith("Yes").astype(float)
    if include_primary_diagnosis:
        # Exploratory only: this is a billing-labelled field whose availability time is
        # unresolved in the public workbook, so it must never enter the Route A primary model.
        diagnosis = pd.get_dummies(df.iloc[:, 2].astype(str).str.strip(), prefix="Primary_ICD10", dtype=float)
        x = pd.concat([x, diagnosis], axis=1)

    # Presence is the only observable state in these fields; it is not an independent
    # missingness mechanism and therefore receives no additional indicator.
    for index, name in [(22, "Aspirin"), (23, "HTN_meds"), (24, "Hyperlipidemia"),
                        (25, "Diabetes"), (26, "Depression"), (35, "Anticoagulant")]:
        x[name] = df.iloc[:, index].notna().astype(float)

    flag_candidates = ["Last_known_well", "tPA_eligibility", "Systolic", "Glucose",
                       "LDL", "HbA1c", "Troponin", "Smoking", "NIHSS"]
    return x.astype(float), flag_candidates


def prepare_fold(x_train, x_test, flag_candidates, add_flags):
    imputer = SimpleImputer(strategy="median")
    train = imputer.fit_transform(x_train)
    test = imputer.transform(x_test)
    if add_flags:
        train_flags = x_train[flag_candidates].isna().astype(float).to_numpy()
        test_flags = x_test[flag_candidates].isna().astype(float).to_numpy()
        train = np.column_stack([train, train_flags])
        test = np.column_stack([test, test_flags])
    scaler = StandardScaler()
    return scaler.fit_transform(train), scaler.transform(test)


def predict(model_name, x_train, y_train, x_test):
    if model_name == "multinomial_logistic":
        model = LogisticRegression(C=0.3, max_iter=3000)
    elif model_name == "cumulative_logit":
        model = OrdinalL2(alpha=0.01)
    else:
        raise ValueError(model_name)
    model.fit(x_train, y_train)
    return model.predict(x_test)


def evaluate(y_true, y_pred):
    return {
        "qwk": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "ordinal_mae": float(mean_absolute_error(y_true, y_pred)),
    }


def run(repeats: int, single_encounter_only: bool, five_class: bool, include_native: bool) -> dict:
    df = pd.read_excel(DATA_FILE)
    if single_encounter_only:
        df = df.loc[df.iloc[:, 1].astype(str).str.strip().eq("1 of 1")].copy()
    outcome_map = ({"Home": 0, "Home with Help": 1, "Specialized Care": 2,
                    "Hospice": 3, "Expired": 4} if five_class else
                   {"Home": 0, "Home with Help": 1, "Specialized Care": 2,
                    "Hospice": 3, "Expired": 3})
    y = df.iloc[:, 3].map(outcome_map).to_numpy(dtype=int)
    x, flag_candidates = build_features(df)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=20260801)
    rows = []
    for split, (tr, te) in enumerate(cv.split(x, y), start=1):
        for encoding, add_flags in [("base_imputation", False), ("imputation_plus_flags", True)]:
            xt, xv = prepare_fold(x.iloc[tr], x.iloc[te], flag_candidates, add_flags)
            for model_name in ("multinomial_logistic", "cumulative_logit"):
                pred = predict(model_name, xt, y[tr], xv)
                rows.append({"split": split, "encoding": encoding, "model": model_name,
                             **evaluate(y[te], pred)})
        # HistGradientBoosting natively learns a route for NaN values. It receives the
        # raw locked feature set, rather than an imputed or indicator-augmented variant.
        if include_native:
            native = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
                                                     max_leaf_nodes=7, l2_regularization=1.0,
                                                     random_state=20260801)
            native.fit(x.iloc[tr], y[tr])
            rows.append({"split": split, "encoding": "native_missing", "model": "hist_gradient_boosting",
                         **evaluate(y[te], native.predict(x.iloc[te]))})
    result = {"n": int(len(df)), "n_splits": int(5 * repeats), "single_encounter_only": single_encounter_only,
              "five_class": five_class,
              "includes_native_tree": include_native,
              "feature_count_base": int(x.shape[1]), "n_indicator_candidates": len(flag_candidates), "fold_metrics": rows}
    return result


def summarise(result: dict) -> list[dict]:
    frame = pd.DataFrame(result["fold_metrics"])
    summary = frame.groupby(["model", "encoding"])[["qwk", "macro_f1", "ordinal_mae"]].agg(["mean", "std"])
    return [{"model": model, "encoding": encoding,
             **{f"{metric}_{stat}": round(float(row[(metric, stat)]), 4)
                for metric in ("qwk", "macro_f1", "ordinal_mae") for stat in ("mean", "std")}}
            for (model, encoding), row in summary.iterrows()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--single-encounter-only", action="store_true")
    parser.add_argument("--five-class", action="store_true")
    parser.add_argument("--skip-native-tree", action="store_true")
    args = parser.parse_args()
    result = run(args.repeats, args.single_encounter_only, args.five_class,
                 include_native=not args.skip_native_tree)
    result["summary"] = summarise(result)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    suffix = "_single_encounter" if args.single_encounter_only else ""
    suffix += "_five_class" if args.five_class else ""
    suffix += "_no_native" if args.skip_native_tree else ""
    output = OUT_FILE.with_name(f"{OUT_FILE.stem}{suffix}.json")
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))
    print(f"Saved results to {output}")


if __name__ == "__main__":
    main()
