# Sparse Ordinal Regression with Heterogeneous Missing Data for Stroke Outcome Prediction

## Overview

This repository contains the official implementation of:

> *"Sparse Ordinal Regression with Heterogeneous Missing Data Encoding via DC Programming: Application to Stroke Discharge Outcome Prediction"*

## Structure

```
├── src/                    # Core library
│   ├── preprocessing.py    # Fold-internal data pipeline
│   ├── ordinal_model.py    # Cumulative logit model (monotonic thresholds)
│   ├── dca_scad.py         # DCA-SCAD solver
│   ├── baselines.py        # Baseline models
│   └── metrics.py          # Evaluation metrics & statistical tests
├── experiments/            # Reproducible experiment scripts
│   ├── main_cv.py          # Main nested CV comparison
│   ├── missingness_ablation.py    # Four-way feature ablation
│   ├── heterogeneous_ablation.py  # Heterogeneous vs unified encoding
│   ├── simulation.py       # Monte Carlo oracle property
│   ├── stability_analysis.py      # Bootstrap stability
│   ├── temporal_validation.py     # Time-split validation
│   ├── calibration.py      # Calibration analysis
│   └── subgroup_analysis.py       # Subgroup fairness
├── configs/                # Configuration files
├── outputs/                # Generated tables and figures
├── paper/                  # LaTeX manuscript
├── archive/                # Historical prototypes (not for results)
└── requirements.txt        # Python dependencies
```

## Reproducibility

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run main experiment:
   ```bash
   python experiments/main_cv.py
   ```

3. Run ablation studies:
   ```bash
   python experiments/missingness_ablation.py
   python experiments/heterogeneous_ablation.py
   ```

4. Run supplementary analyses:
   ```bash
   python experiments/simulation.py
   python experiments/stability_analysis.py
   python experiments/temporal_validation.py
   python experiments/calibration.py
   python experiments/subgroup_analysis.py
   ```

## Data

The stroke dataset (`StrokeDataRepositoryV3.xlsx`) is from the Harvard Dataverse
"Complete Stroke Data Repository V3.0".

## Key Improvements over Archived Code

1. **Fold-internal preprocessing**: All imputation, scaling, and spline fitting
   now happen strictly inside each CV fold — no test-fold information leakage.

2. **Monotonic threshold reparameterisation**: `theta_k = theta_{k-1} + softplus(delta_k) + eps`
   replaces `np.sort()` — thresholds are strictly ordered by construction.

3. **Clean code structure**: 14 redundant scripts reduced to a modular library
   with 5 source files and 8 experiment scripts.

## License

See paper for data usage terms. Code is provided for research reproducibility.
