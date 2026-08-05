# GitHub release checklist

- [ ] Create a new release from the supplied code package; do not upload the public source workbook unless its licence explicitly permits redistribution.
- [ ] Verify `requirements.txt`, `GITHUB_RELEASE_README.md`, `experiments/`, `src/`, `outputs/tables/`, and `route_a_submission/` are present.
- [ ] Run the commands in `mdpi_submission/RUN_REPRODUCIBILITY.md` from a fresh environment.
- [ ] Confirm the regenerated main values are 0.4604 (base) and 0.4860 (indicator-augmented) QWK.
- [ ] Add a release tag and archive the exact tag in Zenodo or another DOI-minting service only after final author approval.
- [ ] Add the final article citation and DOI after publication or acceptance, as appropriate.
- [ ] Check that no credentials, private data, editor correspondence, or author-only administrative files are included.
