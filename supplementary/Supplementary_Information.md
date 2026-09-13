# Supplementary Information

## Table S1. Variable dictionary and time-availability decisions

Machine-readable version: `tables/Table_S1_variable_dictionary.csv`.
The unit of analysis is an encounter. Explicit availability masks were added only
for the nine eligible fields listed as such; blank medication/comorbidity fields
were treated as absence because their source semantics were presence/absence.

## Table S2. Paired outer-fold results for the primary nested analysis

Machine-readable version: `tables/Table_S2_paired_outer_fold_QWK.csv`. Each row
is one of 25 repeated nested outer splits and reports its training-selected C
value. Mean paired QWK difference was 0.0256 (SD 0.0234); median 0.0289, IQR 0.0132--0.0363, range -0.0232 to 0.0750. Indicators were higher in 21/25 splits. These resampling partitions are correlated; the table is descriptive and is not an independent-cohort confidence interval or hypothesis test.

## Table S3. Consolidated sensitivity analyses

Machine-readable version: `tables/Table_S3_sensitivity_summary.csv`. All rows
compare the same value-only representation with the same representation plus
explicit availability indicators. The ICD10 row is an exploratory leakage
sensitivity, not a clinically timed primary model.

## Table S4. Exploratory leave-one-indicator-out ablation

Machine-readable version: `tables/Table_S4_exploratory_ablation.csv`. Rankings
are unadjusted descriptive diagnostics, not causal feature-importance estimates.

## Table S5. Matched alternative-imputation and tree analyses

Machine-readable version: `tables/Table_S5_matched_imputation_and_tree.csv`.
Median, KNN-5, and iterative-imputation multinomial models and median/native-NaN
histogram-gradient-boosting models use the same 25 outer partitions. Imputers and
hyperparameters were fitted or selected inside training data. Fold summaries are
descriptive because repeated partitions overlap.

## Table S6. Synthetic documentation-shift stress test

Machine-readable version: `tables/Table_S6_documentation_shift_summary.csv`.
Observed cells in the nine indicator-eligible fields were randomly masked only in
outer-test data at rates of 5%, 10%, and 20%, with 10 fixed-seed draws per split.
The perturbation is a failure-mode diagnostic, not external validation or a model
of any named hospital workflow.

## Table S7. Exploratory decision-curve values

Machine-readable version: `tables/Table_S7_decision_curve.csv`. The post-hoc
binary action target is specialised care/hospice/death versus home/home help.
Each encounter's five repeated out-of-fold probabilities was averaged before net
benefit was calculated at thresholds 0.10--0.60. No clinical utility threshold was
prespecified; these values do not demonstrate clinical effectiveness.

## Table S8. Encounter-level class diagnostics

Machine-readable version: `tables/Table_S8_class_diagnostics.csv`. Recall and
F1 are calculated after averaging each encounter's five repeated out-of-fold
probability vectors and selecting the maximum-probability class. These values
show that the small global QWK increment does not resolve the very low recall of
the home-with-help category; they should not be interpreted as an independent
external validation result.

## Table S9. Class-weight-balanced sensitivity analysis

Machine-readable version: `tables/Table_S9_class_weight_sensitivity.csv`. The
median-imputed multinomial comparison was repeated with inverse-frequency
balanced class weights and the same 25 outer partitions and inner C grid. Mean
QWK was 0.4635 versus 0.4899 and mean macro-F1 was 0.4164 versus 0.4316 for the
value-only and augmented arms, respectively. The mean paired QWK difference was
+0.0265 and 23/25 splits favoured augmentation. Repeated partitions overlap, so
the table remains a descriptive sensitivity analysis rather than an independent
validation sample.

## Supplementary File S1. Major-revision analysis archive

`Supplementary_File_S1_major_revision_code_and_outputs.zip` contains the
revision-specific analysis scripts, reproducibility README, software
requirements, fold-level and summary CSV files, and the complete JSON output.
The public input workbook is referenced by DOI rather than duplicated.
