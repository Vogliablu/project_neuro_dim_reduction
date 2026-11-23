# Single-session ACC PCA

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

This workflow uses 7 verified neural columns and 1,003 matched trials. It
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
