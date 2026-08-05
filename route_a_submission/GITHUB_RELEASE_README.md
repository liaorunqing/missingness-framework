# Missingness framework for stroke EHR prediction

This package accompanies a single-centre, internally validated reanalysis of a
public stroke EHR registry. It evaluates whether explicit availability states
for selected acute measurements add ordinal-prediction information beyond a
matched median-imputation representation.

## Scope and boundary

The package supports reproducibility of the reported internal analyses. It does
not provide external validation, causal inference, patient-level independent
splitting, a clinical decision-support tool, or deployment readiness.

## Contents

- `experiments/`: audit, primary, time-window, ablation, ordinal-model and ICD10 sensitivity scripts.
- `src/`: implementation of the regularised ordinal baseline.
- `outputs/tables/`: machine-readable JSON results used in the manuscript.
- `route_a_submission/`: figure script, supplementary-table builder and submission-facing reproducibility documentation.
- `requirements.txt`: locked direct Python dependencies.

## Data access

The input dataset is **not redistributed** in this package. Obtain the Complete
Stroke Data Repository V 3.0 from Harvard Dataverse (DOI:
`10.7910/DVN/OYNYB4`) and comply with its terms. Place the unmodified supplied
workbook in the location expected by the analysis scripts.

## Quick start

From the `v1` project root:

```powershell
python -m pip install -r requirements.txt
python experiments/route_a_audit.py
python experiments/route_a_nested_multinomial.py
python experiments/route_a_timing_sensitivity.py
python experiments/route_a_indicator_ablation.py
python experiments/route_a_nested_ordinal.py --seed 20260801
python route_a_submission/build_submission_supplements.py
python route_a_submission/generate_main_figures.py
```

For the complete sequence and input--script--output mapping, read
`route_a_submission/mdpi_submission/RUN_REPRODUCIBILITY.md`.

## Citation and release status

Before public release, replace this paragraph with the final article citation
and archive DOI. Until a tagged release is archived, do not describe the GitHub
repository as an immutable DOI record.
