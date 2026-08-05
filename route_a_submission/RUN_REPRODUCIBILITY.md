# Reproducibility guide

This guide rebuilds the machine-readable results, submission supplement, and
figures from the public source data. It does not download, alter, or upload
data automatically.

## 1. Environment and input

Create a clean Python environment (Python 3.11 was used for this check) and,
from the `v1` directory, install the locked direct dependencies:

```powershell
python -m pip install -r requirements.txt
```

Download the public Complete Stroke Data Repository V 3.0 from Harvard
Dataverse (DOI: `10.7910/DVN/OYNYB4`) and place its supplied workbook(s) in
the data location expected by the existing analysis scripts. Do not substitute
an altered worksheet without recording that change.

## 2. Reproduce the analysis outputs

Run these commands from `v1`. They write JSON files to `outputs/tables/`.

```powershell
python experiments/route_a_audit.py
python experiments/route_a_nested_multinomial.py
python experiments/route_a_timing_sensitivity.py
python experiments/route_a_indicator_ablation.py
python experiments/route_a_nested_ordinal.py --seed 20260801
python experiments/route_a_nested_ordinal.py --seed 20260901
python experiments/route_a_nested_ordinal.py --seed 20261001
python experiments/route_a_icd_sensitivity.py
```

The primary result is `outputs/tables/route_a_nested_multinomial.json`.
The time-window, ablation, ordinal-model and ICD10 sensitivity outputs are
named analogously. The full input--script--output map is machine-readable in
`route_a_submission/mdpi_submission/supplementary/reproducibility_manifest.json`.

## 3. Build submission-facing materials

```powershell
python route_a_submission/build_submission_supplements.py
python route_a_submission/generate_main_figures.py
```

The first command writes Tables S1--S4 and the supplementary narrative under
`route_a_submission/mdpi_submission/supplementary/`. The second writes Figures
2--3 in vector and raster formats under `route_a_submission/figures/`; copy the
current figure files into `mdpi_submission/figures/` before compiling if they
were regenerated.

## 4. Compile the manuscript

```powershell
cd route_a_submission/mdpi_submission
pdflatex main.tex
pdflatex main.tex
```

The supplied MDPI class files remain in `Definitions/`. `main.pdf` is the
compiled manuscript; the supplementary CSV files are the source data behind
the reporting tables. A future public archive should include this guide,
`requirements.txt`, the scripts, all JSON outputs, and the exact manuscript
source. A DOI is intentionally not claimed until the authors create one.
