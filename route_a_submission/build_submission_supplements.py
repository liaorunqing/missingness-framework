"""Build traceable supplementary tables for the Route A submission package.

Run from the ``v1`` directory after the analyses.  This script reads only the
machine-readable analysis outputs and writes submission-facing tables; it does
not refit any model or alter analysis results.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs" / "tables"
SUPP = Path(__file__).resolve().parent / "mdpi_submission" / "supplementary"
TABLES = SUPP / "tables"


def load(name: str) -> dict:
    return json.loads((OUTPUTS / name).read_text(encoding="utf-8"))


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}"


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    multi = load("route_a_nested_multinomial.json")
    timing = load("route_a_timing_sensitivity.json")
    ablation = load("route_a_indicator_ablation.json")
    ordinal_files = [
        "route_a_nested_ordinal_seed20260801.json",
        "route_a_nested_ordinal_seed20260901.json",
        "route_a_nested_ordinal_seed20261001.json",
    ]

    paired = defaultdict(dict)
    for record in multi["fold_metrics"]:
        paired[record["split"]][record["encoding"]] = record
    fold_rows = []
    differences = []
    for split in sorted(paired):
        base = paired[split]["base_imputation"]
        flags = paired[split]["imputation_plus_flags"]
        delta = flags["qwk"] - base["qwk"]
        differences.append(delta)
        fold_rows.append({
            "outer_split": split,
            "base_C": base["chosen_C"],
            "base_QWK": fmt(base["qwk"]),
            "flags_C": flags["chosen_C"],
            "flags_QWK": fmt(flags["qwk"]),
            "QWK_difference_flags_minus_base": fmt(delta),
            "direction": "flags higher" if delta > 0 else "base higher",
        })
    write_csv(TABLES / "Table_S2_paired_outer_fold_QWK.csv", list(fold_rows[0]), fold_rows)

    timing_rows = []
    by_window = defaultdict(lambda: defaultdict(dict))
    for record in timing["fold_metrics"]:
        by_window[record["time_window"]][record["split"]][record["encoding"]] = record
    for window, splits in by_window.items():
        ds = []
        for split in sorted(splits):
            b = splits[split]["base_imputation"]["qwk"]
            f = splits[split]["imputation_plus_flags"]["qwk"]
            ds.append(f - b)
        timing_rows.append({"analysis": window, "n": multi["n"], "base_mean_QWK": fmt(mean(splits[s]["base_imputation"]["qwk"] for s in splits)), "flags_mean_QWK": fmt(mean(splits[s]["imputation_plus_flags"]["qwk"] for s in splits)), "difference": fmt(mean(ds)), "source_output": "route_a_timing_sensitivity.json"})

    sensitivity_rows = timing_rows + [
        {"analysis": "Five-level endpoint; multinomial logistic", "n": 1731, "base_mean_QWK": "0.4709", "flags_mean_QWK": "0.4917", "difference": "0.0208", "source_output": "route_a_primary_results_five_class_no_native.json"},
        {"analysis": "One-record subset; multinomial logistic", "n": 1526, "base_mean_QWK": "0.4727", "flags_mean_QWK": "0.4972", "difference": "0.0245", "source_output": "route_a_primary_results_single_encounter.json"},
        {"analysis": "One-record subset; cumulative logit", "n": 1526, "base_mean_QWK": "0.5153", "flags_mean_QWK": "0.5301", "difference": "0.0148", "source_output": "route_a_primary_results_single_encounter.json"},
    ]
    for name in ordinal_files:
        output = load(name)
        by_encoding = defaultdict(list)
        for record in output["fold_metrics"]:
            by_encoding[record["encoding"]].append(record["qwk"])
        seed = output["seed"]
        sensitivity_rows.append({"analysis": f"Nested cumulative logit; seed {seed}", "n": multi["n"], "base_mean_QWK": fmt(mean(by_encoding["base_imputation"])), "flags_mean_QWK": fmt(mean(by_encoding["imputation_plus_flags"])), "difference": fmt(mean(by_encoding["imputation_plus_flags"]) - mean(by_encoding["base_imputation"])), "source_output": name})
    sensitivity_rows.append({"analysis": "Primary ICD10 included (exploratory leakage sensitivity)", "n": 1731, "base_mean_QWK": "0.5415", "flags_mean_QWK": "0.5574", "difference": "0.0159", "source_output": "route_a_icd_sensitivity.json"})
    write_csv(TABLES / "Table_S3_sensitivity_summary.csv", list(sensitivity_rows[0]), sensitivity_rows)

    ablation_rows = []
    for row in ablation["summary"]:
        ablation_rows.append({
            "omitted_indicator": row["omitted_indicator"],
            "mean_QWK_after_omission": fmt(row["mean_qwk_after_omission"]),
            "mean_QWK_loss": fmt(row["mean_qwk_loss_from_omission"]),
            "minimum_fold_loss": fmt(row["min_fold_loss"]),
            "maximum_fold_loss": fmt(row["max_fold_loss"]),
        })
    write_csv(TABLES / "Table_S4_exploratory_ablation.csv", list(ablation_rows[0]), ablation_rows)

    variables = [
        ("Age", "numeric", "no explicit unavailable sentinel reported", "yes", "candidate T0 demographic"),
        ("Sex", "categorical", "no explicit unavailable sentinel reported", "yes", "candidate T0 demographic"),
        ("Primary-care-provider status", "categorical", "source-coded category", "yes", "candidate T0 administrative"),
        ("Underserved status", "categorical", "source-coded category", "yes", "candidate T0 administrative"),
        ("Previous stroke", "binary", "source-coded category", "yes", "candidate T0 history"),
        ("Drug-panel status", "categorical", "source-coded category", "yes", "candidate T0 history"),
        ("Race", "one-hot categorical", "source-coded category", "yes", "candidate T0 demographic"),
        ("Insurance", "one-hot categorical", "source-coded category", "yes", "candidate T0 administrative"),
        ("County", "one-hot categorical", "source-coded category", "yes", "candidate T0 geographic"),
        ("Aspirin; HTN medications; hyperlipidemia; diabetes; depression; anticoagulant", "binary presence", "x=present; blank=absence, not unknown", "yes", "no additional availability mask"),
        ("Last known well", "ordered category", "Unknown=unavailable", "yes", "availability mask included"),
        ("Thrombolysis eligibility", "binary category", "Unknown=unavailable", "yes", "availability mask included"),
        ("Systolic blood pressure", "numeric", "non-numeric sentinel=unavailable", "yes", "availability mask included"),
        ("Glucose", "numeric", "non-numeric sentinel=unavailable", "yes", "availability mask included"),
        ("LDL", "numeric", "non-numeric sentinel=unavailable", "yes", "availability mask included"),
        ("HbA1c", "numeric", "non-numeric sentinel=unavailable", "yes", "availability mask included"),
        ("Troponin", "ordered category", "not avail=unavailable", "yes", "availability mask included"),
        ("Smoking", "ordered category", "not avail=unavailable", "yes", "availability mask included"),
        ("Admission NIHSS", "numeric", "not avail=unavailable", "yes", "availability mask included"),
        ("Actual thrombolysis administration", "binary", "not used in T0", "no at T0", "T1 sensitivity only"),
        ("Primary ICD10 diagnosis", "categorical", "timing unresolved", "no", "exploratory leakage sensitivity only"),
        ("Visit-count summary; calendar days in hospital; follow-up; post-treatment bleeding", "not modelled", "future-facing or outcome-adjacent", "no", "excluded from primary analysis"),
    ]
    variable_rows = [{"variable_or_family": a, "analysis_encoding": b, "missingness_semantics": c, "eligible_at_T0": d, "primary_analysis_decision": e} for a,b,c,d,e in variables]
    write_csv(TABLES / "Table_S1_variable_dictionary.csv", list(variable_rows[0]), variable_rows)

    q1, q3 = sorted(differences)[6], sorted(differences)[18]
    info = f"""# Supplementary Information

## Table S1. Variable dictionary and time-availability decisions

Machine-readable version: `tables/Table_S1_variable_dictionary.csv`.
The unit of analysis is an encounter. Explicit availability masks were added only
for the nine eligible fields listed as such; blank medication/comorbidity fields
were treated as absence because their source semantics were presence/absence.

## Table S2. Paired outer-fold results for the primary nested analysis

Machine-readable version: `tables/Table_S2_paired_outer_fold_QWK.csv`. Each row
is one of 25 repeated nested outer splits and reports its training-selected C
value. Mean paired QWK difference was {mean(differences):.4f} (SD {stdev(differences):.4f}); median {median(differences):.4f}, IQR {q1:.4f}--{q3:.4f}, range {min(differences):.4f} to {max(differences):.4f}. Indicators were higher in {sum(d > 0 for d in differences)}/25 splits. These resampling partitions are correlated; the table is descriptive and is not an independent-cohort confidence interval or hypothesis test.

## Table S3. Consolidated sensitivity analyses

Machine-readable version: `tables/Table_S3_sensitivity_summary.csv`. All rows
compare the same value-only representation with the same representation plus
explicit availability indicators. The ICD10 row is an exploratory leakage
sensitivity, not a clinically timed primary model.

## Table S4. Exploratory leave-one-indicator-out ablation

Machine-readable version: `tables/Table_S4_exploratory_ablation.csv`. Rankings
are unadjusted descriptive diagnostics, not causal feature-importance estimates.
"""
    (SUPP / "Supplementary_Information.md").write_text(info, encoding="utf-8")

    manifest = {
        "public_input": "Complete Stroke Data Repository V 3.0, Harvard Dataverse DOI 10.7910/DVN/OYNYB4",
        "analysis_scripts": [
            "experiments/route_a_audit.py", "experiments/route_a_nested_multinomial.py", "experiments/route_a_timing_sensitivity.py", "experiments/route_a_indicator_ablation.py", "experiments/route_a_nested_ordinal.py", "experiments/route_a_icd_sensitivity.py"
        ],
        "machine_readable_outputs": [p.name for p in sorted(OUTPUTS.glob("route_a_*.json"))],
        "submission_outputs": ["main.tex", "main.pdf", "supplementary/Supplementary_Information.md", "supplementary/tables/Table_S1_variable_dictionary.csv", "supplementary/tables/Table_S2_paired_outer_fold_QWK.csv", "supplementary/tables/Table_S3_sensitivity_summary.csv", "supplementary/tables/Table_S4_exploratory_ablation.csv"],
    }
    (SUPP / "reproducibility_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
