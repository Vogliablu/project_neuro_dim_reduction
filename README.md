# ACC population analyses

[Notebook 06](notebooks/06_alignment_qc_and_replication.ipynb) investigates the
six exact alignment failures and validates trial-level QC recovery in a new
output directory. It excludes three original neural rows per affected session,
then independently verifies all remaining events and reuses PCA, dPCA and TDR.
The comparison now contains four recording dates from two monkeys. The newly
recovered Lalo session has a negative primary angular contrast and weak
held-out SE prediction; covariate and behavioral-barrier sensitivities remain
reported. See the [QC report](results/alignment_qc_replication/QC_REPORT.md),
[scientific report](results/alignment_qc_replication/REPORT.md), and
[session table](results/alignment_qc_replication/session_results.csv).
Earlier strict-QC reports and all completed neural results remain unchanged.

```bash
.venv/bin/python scripts/16_execute_alignment_notebook.py
```

The independent-recording pilot is in
[notebook 05](notebooks/05_multisession_validation.ipynb), with its
[scientific report](results/multisession_validation/REPORT.md),
[session estimates](results/multisession_validation/session_results.csv), and
[comparison figure](results/multisession_validation/session_comparison.png).
Three additional processed NWBs were prespecified and downloaded with DANDI
checksum verification. Offenbach 2022-12-20 passes the independent audit;
Lalo 2023-02-28 and Offenbach 2023-01-09 remain excluded for exact count/event
alignment failures. Only two sessions total contribute TDR estimates.
Primary geometry is descriptive, sensitive to normalization and covariates,
and provides no consistent incremental held-out switch prediction.

```bash
.venv/bin/python scripts/12_download_pilot_sessions.py
.venv/bin/python scripts/14_execute_multisession_notebook.py
```

`SessionSpec(subject, date, nwb_path, behavior_path)` and the independently gated
`PreparedSession` in `src/project_neuro/session_analysis.py` parameterize the
existing preprocessing, PCA and canonical dPCA methods. The legacy PCA/dPCA/TDR
runners accept an explicit `session_spec=` for a new audit/output directory;
their default calls retain the original Lalo design. New TDR processing is in
`multisession.py`, and paired episode-cluster contrasts in `tdr_statistics.py`.
PCA uses a shared basis across epochs; the pilot dPCA adapter validates feedback
with nested regularization. This pilot does not rerun all legacy dPCA shuffle
and bootstrap figures. Existing notebooks and results are preserved byte for
byte, and the original 95%-coverage subset stays blocked.

The separate TDR analysis is in [notebook 04](notebooks/04_tdr.ipynb), with
[verified behavioral definitions](results/tdr/Lalo_20230223/BEHAVIOR_DEFINITIONS.md)
and a [scientific summary](results/tdr/Lalo_20230223/SUMMARY.md), with full
[methods/results](results/tdr/Lalo_20230223/REPORT.md). It uses independent
OLS coefficient vectors, positive-diagonal QR within each regression, and
sequence-isolated blocked validation on the same 879 trials. Acting-player
versus recorded-animal choice and stored-versus-paper history definitions
are explicitly distinguished. The three target axes are not jointly
orthogonalized. No group Bayesian model is used.

```bash
.venv/bin/python scripts/10_tdr.py
.venv/bin/python scripts/11_execute_tdr_notebook.py
```

The separate exploratory canonical dPCA workflow is documented in
[notebook 03](notebooks/03_dpca.ipynb) and its
[scientific summary](results/dpca/Lalo_20230223/SUMMARY.md), with full methods in
[the report](results/dpca/Lalo_20230223/REPORT.md). It revalidates the
13-column/879-trial population and its matched-trial seven-column control,
uses nested whole-trial validation, and preserves the blocked 95% subset.

```bash
.venv/bin/python scripts/08_dpca.py
.venv/bin/python scripts/09_execute_dpca_notebook.py
```

Canonical source references and their license are cached in
`data/reference/dpca_canonical/`. Outputs and trial-level validation tables
are in `results/dpca/Lalo_20230223/`. Only completed runs with matching
provenance are valid. That workflow runs dPCA separately from TDR.

The audited analysis uses DANDI 001435, Lalo, 2023-02-23. Begin with
[notebook 02](notebooks/02_preprocessing_pca.ipynb). It imports reusable code
from `src/project_neuro/`, verifies neural identities and simultaneous event
alignment, then fits one shared choice/feedback PCA basis.

```bash
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python scripts/06_preprocessing_pca.py
.venv/bin/python -m pytest -q
.venv/bin/python scripts/07_execute_pca_notebook.py
```

The NWB must already exist at `data/raw/sub-Lalo_ses-20230223.nwb`.
Author references are cached at a pinned commit with checksums in
`data/reference/chen_2026/manifest.json`; analysis runs offline.

Outputs, the scientific audit, and limitations are in
[results/pca/Lalo_20230223/README.md](results/pca/Lalo_20230223/README.md).
Only outputs with a matching `run_status.json` marked `complete` are valid.
The environment snapshot is `results/pca/Lalo_20230223/environment.txt`.

The exploratory comparison uses 7 verified neural columns / 1,003 trials and
13 columns / 879 trials, plus a seven-column control on the same 879 trials.
It reports complete covariance spectra, participation ratios, and four
current-trial actor/observer × rewarded/unrewarded mean trajectories. Each
population uses one shared choice/feedback PCA basis for every condition.
The 95% candidate's bin-boundary alignment failure remains blocked.
See [the scientific validation report](results/pca/Lalo_20230223/EXPLORATORY_PCA_VALIDATION.md).

The workflow
preserves missing activity, checks exact spike-count fingerprints, and does
not assume the 30 exported columns correspond to all 52 NWB spike rows.
Cluster-quality annotations remain unverified because stored spike counts
disagree with actual spike-train lengths. See the output report before
interpreting the descriptive trajectories.

`scripts/04_population_analysis.py` and the synthetic results are older
scaffolding, not the audited workflow for this session. No new dPCA, TDR,
or behavioral Bayesian model is run here. The DANDI package's unrelated
pytest plugin is disabled in project test configuration so tests do not
write metadata caches outside the workspace.


## Final PCA slides

Regenerate the redesigned January 20 PCA figures, numerical tables and provenance with the released PCA bases.

    OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/24_pca_presentation.py

Outputs and exact source-data dependencies are documented in [the PCA figure report](results/presentation_final/pca/REPORT.md). The generator requires the corrected HDF5 files, source NWB ZIP and saved corrected PCA models/features. It preserves the original results.


## Final dPCA slide

Regenerate the two-panel social-role and reward-outcome figure from the released Lalo January 20 fit.

    OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/25_dpca_presentation.py

[Methods, exact averaging conventions and input dependencies](results/presentation_final/dpca/METHODS.md) accompany the SVG, PNG, numerical CSVs and reproducibility metadata.


## Final static TDR slides

Regenerate the exact pairwise angle diagrams, paired recording comparison and supplementary bootstrap intervals.

    OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/26_tdr_static_presentation.py

[Methods, source tables and reproducibility metadata](results/presentation_final/tdr_static/METHODS.md) accompany the SVG and 300 dpi PNG figures.
