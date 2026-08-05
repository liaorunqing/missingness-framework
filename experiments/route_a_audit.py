"""Route A descriptive audit for the public stroke registry.

This script intentionally performs no outcome-model fitting. It documents the
data constraints that determine which missingness question is identifiable
before any predictive comparison is interpreted.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency


DATA_FILE = Path("StrokeDataRepositoryV3.xlsx")
OUT_FILE = Path("outputs/tables/route_a_data_audit.json")


def unavailable_masks(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Return masks for fields that contain an explicit unavailable state."""
    a1c = df.iloc[:, 18].astype(str).str.strip().str.replace("<", "", regex=False)
    a1c = a1c.str.replace(">", "", regex=False)
    return {
        "NIHSS": pd.to_numeric(df.iloc[:, 32], errors="coerce").isna(),
        "Systolic": pd.to_numeric(df.iloc[:, 12], errors="coerce").isna(),
        "Glucose": pd.to_numeric(df.iloc[:, 14], errors="coerce").isna(),
        "LDL": pd.to_numeric(df.iloc[:, 16], errors="coerce").isna(),
        "HbA1c": pd.to_numeric(a1c, errors="coerce").isna(),
        "Troponin": df.iloc[:, 20].astype(str).str.strip().eq("not avail"),
        "Smoking": df.iloc[:, 21].astype(str).str.strip().eq("not avail"),
        "Last_known_well": df.iloc[:, 9].astype(str).str.strip().eq("Unknown"),
        "tPA_eligibility": df.iloc[:, 10].astype(str).str.strip().eq("Unknown"),
        "BP_category": df.iloc[:, 13].astype(str).str.strip().eq("not avail"),
    }


def main() -> dict:
    df = pd.read_excel(DATA_FILE)
    outcome = df.iloc[:, 3].astype(str)
    audit = {
        "n_encounters": int(len(df)),
        "outcome_counts": outcome.value_counts().to_dict(),
        "single_encounter_records": int(df.iloc[:, 1].astype(str).str.strip().eq("1 of 1").sum()),
        "multi_encounter_records": int((~df.iloc[:, 1].astype(str).str.strip().eq("1 of 1")).sum()),
        "group_a_encoding": {},
        "explicit_unavailability": {},
    }

    for index, name in [(22, "Aspirin"), (23, "HTN_meds"), (24, "Hyperlipidemia"),
                        (25, "Diabetes"), (26, "Depression"), (35, "Anticoagulant")]:
        values = df.iloc[:, index]
        audit["group_a_encoding"][name] = {
            "non_missing_values": sorted(values.dropna().astype(str).str.strip().unique().tolist()),
            "n_present": int(values.notna().sum()),
            "n_blank": int(values.isna().sum()),
            "identifiability_note": "Only present ('x') and blank occur; a blank indicator is the complement of presence.",
        }

    for name, mask in unavailable_masks(df).items():
        table = pd.crosstab(mask, outcome)
        chi2, p_value, _, _ = chi2_contingency(table)
        n = table.to_numpy().sum()
        cramer_v = float(np.sqrt(chi2 / (n * (min(table.shape) - 1))))
        audit["explicit_unavailability"][name] = {
            "n_unavailable": int(mask.sum()),
            "percent_unavailable": round(float(mask.mean() * 100), 3),
            "outcome_distribution_when_unavailable": (
                pd.crosstab(mask, outcome, normalize="index").loc[True].round(4).to_dict()
                if bool(mask.any()) else {}
            ),
            "unadjusted_chi2": round(float(chi2), 4),
            "unadjusted_p_value": float(p_value),
            "cramers_v": round(cramer_v, 4),
            "interpretation": "Descriptive association only; it does not establish incremental predictive value or causality.",
        }

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))
    print(f"\nSaved audit to {OUT_FILE}")
    return audit


if __name__ == "__main__":
    main()
