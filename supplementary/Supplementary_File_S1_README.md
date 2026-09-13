# Supplementary File S1: major-revision analysis archive

This archive contains the code and machine-readable outputs added in response
to the major-revision reviews. It includes the matched median/KNN/iterative
imputation analyses, the class-weight-balanced multinomial sensitivity analysis,
matched histogram-gradient-boosting analyses, exploratory
decision-curve analysis, synthetic documentation-loss stress test, class-level
diagnostics, and the script used to generate the extended robustness figure.

The public input workbook is not duplicated in this archive. It is available
from Harvard Dataverse as *Complete Stroke Data Repository V 3.0*, Version 1,
DOI 10.7910/DVN/OYNYB4. Place `StrokeDataRepositoryV3.xlsx` in the project root
before running `experiments/route_a_major_revision_experiments.py` and
`experiments/route_a_class_weight_sensitivity.py`.

Repeated outer folds overlap. All fold summaries are descriptive internal
validation results and must not be interpreted as independent-cohort confidence
intervals, external validation, or evidence of clinical effectiveness.
