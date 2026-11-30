# PCA / demixed PCA / TDR: project roadmap

## Exact alignment QC and conditional replication (2026-11-30)

`notebooks/06_alignment_qc_and_replication.ipynb` diagnoses the six blocked
feedback observations by column, bin boundary, rational/binary64 arithmetic,
neighboring trials and pinned author code. A quality-only policy, recorded
before recovered fits, removes the union of failed neural rows from both
epochs and every neural method while keeping original unit/behavioral IDs.
No count, event time or accepted alignment interval is modified.

Lalo 2023-02-28 recovers 20 columns/979 trials (15-column matched control);
Offenbach 2023-01-09 recovers 12 columns/809 trials. All remaining candidate
events and original behavioral-clock correspondences pass independently.
Known behavior is preserved across neural-only gaps, with an explicit
behavioral-barrier censoring sensitivity on the identical neural cohort.
The original 95% block remains unchanged.

The four-session comparison spans two monkeys. New Lalo geometry reverses
the primary contrast's point direction, its interval spans zero, and neural
SE prediction remains weak. Results are conditional and descriptive, with
covariate adjustment, neuron selection and negative held-out findings retained.
See `results/alignment_qc_replication/QC_REPORT.md`, `REPORT.md` and the new
session table/figures. Earlier notebooks 02–05 and results are hash-protected.

## Independent-recording pilot validation (2026-11-30)

`notebooks/05_multisession_validation.ipynb` completes the paired Lalo angular
contrast and independently audits three prespecified small processed NWBs.
Only Offenbach 2022-12-20 passes the full audit (11 columns/814 trials, with
a five-column matched-trial control). Lalo 2023-02-28 and Offenbach 2023-01-09
fail exact feedback count/event constraints and remain excluded. There are
two valid sessions total, not four successful replications.

The same episode draw supplies both angles of each contrast, with captured
tokens/duration adjustment on identical draws. Lalo's adjusted contrast spans
zero. Offenbach's primary geometry retains a positive contrast, but its
five-column control is uncertain and its neural SE readout is weak. Adding
neural SE does not improve the behavioral baseline consistently. These are
descriptive pilot results, without a population-level significance claim.

Reusable `SessionSpec`/`PreparedSession` audits revalidate subject/agent choice,
original behavioral history, spike fingerprints and event timing per file.
PCA/dPCA/TDR accept explicit session specifications and retain independent
populations. Cross-validation reconstructs target dependencies within each
partition. Coverage, failed sessions/folds and original identities are saved
in `results/multisession_validation/`; see its `REPORT.md`. All completed
single-session notebooks/results are retained and hash-protected. No new
dimensionality-reduction method is introduced.

## Sequence-validated exploratory TDR (2026-11-30)

`notebooks/04_tdr.ipynb` and `scripts/10_tdr.py` run the independent TDR
modules in `src/project_neuro/tdr*.py`. The 13- and seven-column populations
share the original 879 trial IDs and feedback bins 30–35. Outcome and switch
axes follow the published indicator signs and separate positive-diagonal
QR decompositions. The acting-player choice used in author code is compared
with the recorded animal's choice; conservative paper-defined congruent
history chains are distinguished from the more permissive stored tags.

Future-switch targets are reconstructed entirely inside each blocked
behavioral train/test partition, including original trials without retained
spikes. Cross-boundary target dependencies are censored. Results include
signed angles, episode-cluster and random-half variability, fixed-population
normalization/balance/choice/drift/token sensitivities, and held-out switch
readouts compared with behavioral covariates. The 95% subset stays blocked.
See `results/tdr/Lalo_20230223/REPORT.md` and `BEHAVIOR_DEFINITIONS.md`.
This single-session exploratory geometry does not establish a line attractor,
causal encoding, or generalization across animals/sessions.

## Exploratory canonical dPCA workflow (2026-11-30)

`notebooks/03_dpca.ipynb` and `scripts/08_dpca.py` run the separate audited
dPCA workflow in `src/project_neuro/dpca*.py`. It reuses verified preprocessing,
with 13 neural columns and a seven-column control on the same 879 trial IDs.
Feedback bins 30–35 cover 0–600 ms; choice is a separate retrospective-outcome
comparison. The seven factorial marginalizations use canonical regularized
reduced-rank regression, nested training-only tuning, whole-trial outer folds,
balanced-count sensitivity, trial-order/nuisance QC, block bootstrap intervals,
and restricted trial-label negative controls. The 95% subset remains blocked.

The completed run, limitations, trial identities, held-out metrics, and source
references are recorded in `results/dpca/Lalo_20230223/REPORT.md` and provenance.
Interpret descriptive components separately from held-out reproducibility;
no causal, confirmatory label-significance, or across-session inference follows
from this one recording. TDR is implemented separately as described above.

## Current single-session implementation (2026-11-30)

Use `scripts/06_preprocessing_pca.py` and
`notebooks/02_preprocessing_pca.ipynb` for the audited Lalo 2023-02-23 PCA.
The reusable modules are in `src/project_neuro/`. The implementation verifies
the actual array axes through exact spike fingerprints, maps all 30 columns
to NWB spike rows, and checks common event timing before fitting the primary
7-column, 1,003-trial population. Choice and feedback use the same normalization
and PCA basis. Missingness, alternative inclusion rules, and annotation
limitations are recorded in `results/pca/Lalo_20230223/README.md`.

The exploratory validation now independently gates the 13-column/879-trial
population, adds a 7-column/879-trial selection control, complete spectra and
participation ratios, and four current-trial role/outcome mean trajectories.
Each population has one basis shared across all conditions and both epochs.
The 95% candidate remains blocked by contradictory bin-boundary assignments
on feedback trial 687. See `EXPLORATORY_PCA_VALIDATION.md` in the output directory.
Validated populations support an exploratory dPCA pilot with a separately
designed validation procedure; statistical condition claims remain unestablished.

The older steps and scripts below are historical planning/scaffolding.
Do not use their assumed role codes or conversion settings for this session.
Original cluster quality remains unverified; broader populations require
their own event checks. The separate dPCA workflow above supersedes the old
deferral; the separate TDR workflow is described above.

## Scientific aim

Use the ACC neural recordings from Chen et al. (2026), DOI 10.1038/s41586-025-09885-0,
to determine whether population dynamics and coding axes differ between actor and observer,
and whether outcome representations converge onto a common switch-evidence (SE) dimension.

**Important:** DANDI:001435 is ~804 GiB across 101 assets. Avoid downloading the entire archive.
The group ZIP contains *code only*; it does not contain the NumPy/CSV neural data referred
to by the existing Fisher-information scripts.

## Phases / deliverables

| Phase | Action | Pass criterion / output |
|---|---|---|
| 0 - Data | Inventory DANDI; obtain one selected single-session NWB file *or* existing team's trials.csv, feedback.npy. | Confirm true event labels, unit IDs, role/outcome encoding, and time axis; record raw provenance. |
| 1 - QC | Separate by monkey and recording session; map trial events; check units, spike coverage, class counts, missingness, temporal drift. | QC table, trial counts; no mixing non-simultaneous neurons in a covariance matrix. |
| 2 - PCA | Build firing-rate matrix, use common normalization and conditions; fit PCA to task-evoked condition means; project trajectories and scree plot. | PC trajectories for actor and observer × reward; explained variance and confidence estimates. |
| 3 - dPCA | Marginalize across time, role and outcome, estimate demixed axes by reduced-rank regression; cross-validate on held-out trials. | Time, role, outcome, interaction components; marginalization reconstruction and shuffled-null controls. |
| 4 - TDR | Regress standardized outcome-window activity on unrewarded/rewarded and left/right choice separately for actor and observer. Derive SE from distance to future behavioral switch. | Actor outcome, observer outcome and SE vectors; pairwise angles with split-half intervals and behavior linking. |
| 5 - Replicate | Repeat across recording sessions and monkeys; balance conditions and compare across task epochs. | Session-level summary, uncertainty, exploratory vs confirmatory distinction, reproducible final plots. |

## Crucial methodological decisions

- **Population identity:** neuron columns must refer to simultaneously recorded units *within a single session/subject*. Do not pool 1,628 units into one instantaneous population.
- **Outcome epoch for paper-matched TDR:** 600 ms *after* outcome. For the first PCA pass, use 0.0–0.6 seconds after outcome, and optionally [-0.6,1.0] for trajectories. The original paper estimated rates using sliding 100-ms windows shifted by 10 ms, then used 600-ms analysis windows. The group's current preprocessed arrays appear to use a different 10 Hz binning convention (`--start -2.95`, `--fps 10`); verify that alignment before using it.
- **Condition counts:** role × outcome is a 2×2 design. Use balanced counts for descriptive PCA and dPCA; report if an outcome cell is too small. Actor/observer trial assignment is not identical to the identity of the person being recorded.
- **TDR source:** Chen et al., Methods, equations (7)–(9): `Z = beta_outcome * I_unrewarded + beta_choice * I_left_right + intercept` (fit actor and observer separately). `Z = beta_SE * N_preswitch + beta_choice * I_left_right + intercept` for SE. `N_preswitch` is -1, -2 or -3 (capped), based on distance to the next behavioral switch.
- **Angles:** `acos(dot(a,b)/(||a|| ||b||))`, measured between independently estimated coding vectors. Don't orthogonalize actor/observer/SE against each other: that would force the target angles to 90° by construction. Fit with held-out trials, check sign conventions, and report split-half confidence intervals.
- **Interpretation:** PCA explains variance, not accumulated evidence; dPCA separates chosen task marginalizations, not causal mechanisms; TDR axes are correlational, not proof of a line attractor.
- **Validation:** use trial-held-out evaluation, not a test set reused to choose units or hyperparameters. Compare session-by-session; consider class imbalance, spike history/nonstationarity, and finite-sample noise.


## Steps on your own internet-connected machine

### 1. Create the Python environment

Open a terminal inside the `neural_population_project` directory.

Install `uv` first if it is not already installed:
https://docs.astral.sh/uv/getting-started/installation/

Create a virtual environment using Python 3.11:

```bash
uv venv --python 3.11
```

This creates a `.venv` directory.

### 2. Install dependencies

Install the project requirements:

```bash
uv pip install -r requirements.txt
```

Install the additional packages for downloading and reading DANDI recordings:

```bash
uv pip install dandi pynwb
```

No manual activation of `.venv` is necessary when using `uv run`.

### 3. Inspect the DANDI dataset

Generate an inventory of available recording files:

```bash
uv run --no-project python scripts/01_dandi_inventory.py \
  --output data/dandi_manifest.csv \
  --limit-gib 5
```

This command:
- Queries DANDI dataset 001435.
- Lists available recording assets and file sizes.
- Saves the inventory to `data/dandi_manifest.csv`.
- Suggests a download command for the smallest asset under 5 GiB, if one exists.

**Important:** This step does not download the neural recordings.

Do not automatically download the smallest file. First verify that it contains suitable neural recordings, including spike times, unit identifiers, and relevant behavioral metadata.

### 4. Download one recording session

After selecting a suitable NWB asset from the inventory, download it using the DANDI CLI.

The inventory script prints an example download command. Run the command with `uv run`:

```bash
uv run --no-project dandi download \
  --output-dir data/raw \
  "https://api.dandiarchive.org/api/assets/bf139096-32cf-4df9-9fe9-83664e3e0a6a/download/"
```

Replace `SELECTED_ASSET_DOWNLOAD_URL` with the actual URL printed by the inventory script. I first chose the lightest one to test the pipeline actually works.

Do not download the entire DANDI dataset. Start with one suitable recording session.



download another sample, because the first one had no sessions
```bash
ASSET_URL=$(uv run --no-project python -c '
import pandas as pd
df = pd.read_csv("data/dandi_manifest.csv")
print(df.loc[
    df["path"] == "sub-Lalo/sub-Lalo_ses-20230223.nwb",
    "download_url"
].iloc[0])
')

uv run --no-project dandi download \
  --output-dir data/raw \
  "$ASSET_URL"
```

### 5. Inspect the downloaded NWB file

Once the recording is downloaded, inspect its structure:

```bash
uv run --no-project python scripts/02_inspect_nwb.py \
  data/raw/sub-Lalo_ses-20230216_ecephys.nwb
```

```bash
uv run --no-project python scripts/02_inspect_nwb.py \
  data/raw/sub-Lalo_ses-20230223.nwb
```


Verify:
- Recorded neurons and unit identifiers.
- Spike timestamps.
- Trial metadata.
- Actor/observer roles.
- Reward/no-reward conditions.
- Left/right choices.
- Event timestamps.
- Session and subject identifiers.

**Stop here before converting the data.**

The actual NWB schema must be inspected before selecting event and condition column names.

### 6. Convert NWB data into analysis arrays

Only after confirming the NWB metadata, run:

```bash
uv run --no-project python scripts/02b_nwb_to_arrays.py \
  --nwb path/to/downloaded_session.nwb \
  --event-column VERIFIED_OUTCOME_TIME_FIELD \
  --role-column VERIFIED_ROLE_FIELD \
  --reward-column VERIFIED_OUTCOME_FIELD \
  --choice-column VERIFIED_CHOICE_FIELD \
  --subject M1 \
  --session SESSION_ID \
  --out data/converted
```

The capitalized values are placeholders. Replace them with the verified field names from the NWB file.

This conversion script has not yet been validated end-to-end on the real dataset.

### 7. Run the population analysis

After verifying the converted arrays:

```bash
uv run --no-project python scripts/04_population_analysis.py \
  --trials data/converted/trials.csv \
  --feedback data/converted/feedback.npy \
  --subject M1 \
  --session SESSION_ID \
  --out results/session_1
```

Replace `SESSION_ID` with the actual session identifier.

This performs the available baseline population analyses, including PCA, exploratory demixing, and TDR when the required behavioral labels exist.

Canonical dPCA and full cross-validated TDR analyses require further validation.

### Alternative: use the group's preprocessed neural arrays

If teammates already have `trials.csv` and `feedback.npy`, the DANDI download and NWB conversion steps can be skipped.

First validate the arrays:

```bash
uv run --no-project python scripts/03_import_group_arrays.py \
  --trials path/to/trials.csv \
  --feedback path/to/feedback.npy
```

Then run the population analysis:

```bash
uv run --no-project python scripts/04_population_analysis.py \
  --trials path/to/trials.csv \
  --feedback path/to/feedback.npy \
  --subject M1 \
  --session SESSION_ID \
  --out results/M1_SESSION_ID \
  --time-start -2.95 \
  --fps 10
```

**Important:** The values `--time-start -2.95` and `--fps 10` come from the group's existing Fisher-information scripts. Verify them against the actual preprocessing pipeline before interpreting results.

### 8. Run the synthetic tests (optional)

The starter project includes simulated neural data for testing the analysis code.

Generate synthetic data:

```bash
uv run --no-project python scripts/05_make_synthetic_demo.py \
  --out data/synthetic
```

Run the analysis:

```bash
uv run --no-project python scripts/04_population_analysis.py \
  --trials data/synthetic/trials.csv \
  --feedback data/synthetic/feedback.npy \
  --subject M1 \
  --session DEMO \
  --out results/synthetic \
  --synthetic
```

Run the mathematical unit tests:

```bash
uv run --no-project python -m pytest -q tests/test_math.py
```

These tests verify basic code functionality. They do not establish any empirical neuroscience findings.

### Immediate next milestone

For now, complete Steps 1–3 only.

Inspect the terminal output of the DANDI inventory before selecting and downloading a recording.

The immediate goal is to obtain one valid neural recording session and produce the first real PCA analysis.
cripts/02b_nwb_to_arrays.py` with EXPLICIT confirmed field mappings (not guessed NWB columns).

## References

- Chen et al. (2026), Nature, DOI: 10.1038/s41586-025-09885-0, Fig. 3 & Fig. 4, Methods.
- Mante et al. (2013), Nature, context-dependent computation, targeted dimensionality reduction.
- Kobak et al. (2016), eLife, demixed principal component analysis.
- DANDI, https://dandiarchive.org/dandiset/001435
- Authors' code: https://github.com/jazlab/RC_SR_NV_SBY_MJ_2025 (`pyTdr/`)
