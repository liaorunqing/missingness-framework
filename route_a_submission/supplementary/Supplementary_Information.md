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
