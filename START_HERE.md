# Neural population analysis starter (PCA / dPCA-style / TDR)

**Project:** Chen, Radkani, Valluru, Yoo & Jazayeri (2026), *Evidence accumulation from experience and observation in the cingulate cortex*, DOI 10.1038/s41586-025-09885-0.

**What is in this archive:**

- `ROADMAP.md`: ordered scientific milestones and methodological cautions.
- `scripts/01_dandi_inventory.py`: enumerate assets + sizes before choosing a download (requires internet).
- `scripts/02_inspect_nwb.py`: inspect a real NWB session (requires PyNWB and NWB data).
- `scripts/02b_nwb_to_arrays.py`: extract spike rates from a single NWB session after **explicitly verifying** event/role/outcome/choice columns.
- `scripts/03_import_group_arrays.py`: validate the preprocessed format expected by your team's Fisher-information scripts.
- `scripts/04_population_analysis.py`: baseline PCA, exploratory regularized reduced-rank demixing, and TDR (paper equations 7--9 when choice & switch labels are available).
- `scripts/05_make_synthetic_demo.py`: produces SYNTHETIC data for testing scripts only.
- `tests/test_math.py`: mathematical unit tests (ANOVA marginals, vectors, pre-switch labels).
- `observation-learning-project-main/`: your uploaded group code, unchanged.
- `data/synthetic/` and `results/synthetic/`: reproducible simulated example with **no empirical conclusions**.

**What is NOT in this archive:** genuine session NWB files or the teammate's `trials.csv` and `feedback.npy` neural arrays. No real neural-data PCA, dPCA or TDR plots have been made here; external network downloads were blocked in this environment. Official dataset: https://dandiarchive.org/dandiset/001435 (listed as ~804 GiB across 101 assets). Avoid downloading the whole thing.

## Fast path A: the team's preprocessed arrays

The uploaded `Fisher Information/*.py` scripts indicate these inputs:
- `trials.csv` with `neural_index`, `session_id`, `subject`, `role`, `reward`, and chronological trial labels.
- `feedback.npy` shaped `[trial, time, global_neuron]`, with matching `neural_index`.
- Left/right `choice` column must be present for paper-matched TDR. Otherwise PCA and demixing run and TDR is skipped explicitly.

```bash
pip install -r requirements.txt
python scripts/03_import_group_arrays.py --trials /path/trials.csv --feedback /path/feedback.npy
python scripts/04_population_analysis.py \
  --trials /path/trials.csv --feedback /path/feedback.npy \
  --subject M1 --session REAL_SESSION_ID --choice-column choice \
  --time-start -2.95 --fps 10 --out results/M1_real_session
```

**Check:** `-2.95` and `10` are inherited from the uploaded Fisher-analysis scripts, not independently validated against your neural files. Inspect actual alignment and units (Hz vs counts vs normalized rates).

## Fast path B: DANDI NWB session

On a machine with internet access:

```bash
pip install -r requirements.txt
pip install dandi pynwb
python scripts/01_dandi_inventory.py --output data/dandi_manifest.csv --limit-gib 5
```

Select a *suitable* recording session (not necessarily the smallest asset). A download command specific to the first asset under the size cap is printed. You can also browse/download one asset at https://dandiarchive.org/dandiset/001435/files. Do NOT run `dandi download DANDI:001435` without enough disk space and bandwidth.

After obtaining one `.nwb` file:

```bash
python scripts/02_inspect_nwb.py /path/one_session.nwb
python scripts/02b_nwb_to_arrays.py \
  --nwb /path/one_session.nwb \
  --event-column VERIFIED_OUTCOME_TIME_FIELD \
  --role-column VERIFIED_ROLE_FIELD \
  --reward-column VERIFIED_OUTCOME_FIELD \
  --choice-column VERIFIED_CHOICE_FIELD \
  --subject M1 --session SESSION_ID --out data/converted
python scripts/04_population_analysis.py \
  --trials data/converted/trials.csv --feedback data/converted/feedback.npy \
  --subject M1 --session SESSION_ID --out results/session_1
```

The capitalized mappings above are *placeholders*, not field names from the real dataset. Convert only after confirming the NWB schema. The NWB conversion script has not been end-to-end validated on a real NWB file, because no NWB was available here.

## Reproduce the synthetic smoke test

```bash
python scripts/05_make_synthetic_demo.py --out data/synthetic
python scripts/04_population_analysis.py \
  --trials data/synthetic/trials.csv --feedback data/synthetic/feedback.npy \
  --subject M1 --session DEMO --out results/synthetic --synthetic
python -m pytest -q tests/test_math.py
```

Four mathematical tests passed in the creation environment. This demonstrates that the pipeline runs, not that the neuroscience hypotheses are supported.

## Before using results in the submission

1. Validate the true event labels and time centering, baseline, unit inclusion, and sampling/binning. The paper's single-unit analysis uses 100-ms windows shifted 10 ms, with 600-ms windows for TDR.
2. Check whether the actors and observers are defined relative to each individual subject. Never merge across animals or nonsimultaneous sessions as if the same neural population.
3. Add trial-held-out cross-validation for all demixing and TDR coefficient stability, and neuron-count controls; present session-level estimates, not only pooled means.
4. For canonical regularized dPCA, replace/check the exploratory demixing against the original Kobak et al. (2016) implementation and use proper cross-validated regularization. The provided pipeline does **not** claim exact canonical dPCA.
5. The TDR script uses left/right choices and a known next behavioral switch, and skips SE if trial continuity is unknown. Compare its treatment of switch labels and covariates with the original authors' implementation (`pyTdr`).
