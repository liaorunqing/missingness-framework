# Availability-State Augmentation for Stroke Discharge-Disposition Prediction

This repository accompanies the manuscript *Availability-State Augmentation for Stroke Discharge-Disposition Prediction: A Theoretical and Empirical Study*.

It evaluates whether explicit, source-defined EHR availability states add predictive information beyond matched value-only representations in a public single-centre stroke registry. The repository provides the code, machine-readable outputs, and robustness analyses supporting the study's availability-aware prediction framework. External and prospective validation remain important next steps toward clinical translation.

## Repository contents

- `experiments/`: primary, timing, endpoint, learner, imputation, documentation-shift, class-weight, and ablation analyses.
- `src/`: cumulative-logit and supporting modelling utilities.
- `outputs/tables/`: machine-readable results reported in the manuscript.
- `analysis_support/`: supplementary-table and figure-generation scripts plus exported figures.
- `supplementary/`: variable dictionary, fold-level results, sensitivity summaries, and reproducibility manifest.
- `requirements.txt`: tested direct Python dependencies.

## Data access

The authoritative source workbook is available as Complete Stroke Data Repository V 3.0 from Harvard Dataverse, DOI `10.7910/DVN/OYNYB4`. Users should obtain the dataset from the provider, comply with its terms, and place the unmodified workbook at the repository root as:

```text
StrokeDataRepositoryV3.xlsx
```

## Environment

Python 3.12 was used for the revision analyses.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Core reproduction sequence

Run commands from the repository root:

```powershell
python experiments/route_a_audit.py
python experiments/route_a_primary_analysis.py
python experiments/route_a_nested_multinomial.py
python experiments/route_a_timing_sensitivity.py
python experiments/route_a_indicator_ablation.py
python experiments/route_a_icd_sensitivity.py
python experiments/route_a_nested_ordinal.py --seed 20260801
python experiments/route_a_nested_native_tree.py --seed 20260801
python experiments/route_a_major_revision_experiments.py
python experiments/route_a_class_weight_sensitivity.py
python analysis_support/build_submission_supplements.py
python analysis_support/generate_main_figures.py
```

Some analyses are computationally intensive. The committed machine-readable outputs permit direct verification of the reported values without rerunning every model.

## Expected primary result

For the four-category T0 nested multinomial comparison, mean QWK is approximately 0.4604 for the value-only representation and 0.4860 for the availability-state-augmented representation. These values are descriptive means over 25 correlated repeated outer splits.

## Reuse and release status

No software licence has yet been selected in this release candidate. The authors should choose and add an appropriate licence before public release. Add the final article citation and archival DOI after acceptance or publication, as appropriate.
