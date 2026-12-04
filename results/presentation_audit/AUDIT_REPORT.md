# Presentation audit

The validated PCA, dPCA, static TDR and nine-window temporal fits were preserved. The dense schedule is a valid extension at its nine shared windows, with matched trials, units and bootstrap results. Its additional time points have a different reliability assessment. The corrected main presentation uses the original support-aware schedule.

One implementation bug was confirmed in future next-choice fitting. presentation_analysis.py previously consumed row-level eligible contact ledgers without requiring the session's completed activity audit to pass. The global activity_validated gate is now required. New 3D captions identify the display as an approximate projection. No full-cohort bootstrap rerun was necessary.

The paired changes remain +4.0° for Lalo and −17.6° for Offenbach. The +2.8°/−12.5° summaries subtract independently computed endpoint medians. Both estimands and their sample sizes are retained in estimands.csv. Corrected early–late claims use matched recording differences. None of the 41 matched primary recordings meets joint support at both endpoints. Late-axis orientation remains scientifically inconclusive.

The 3D projection maximum observed pairwise distortion was 59.8°. Retained energy ranged from 50.7% to 56.7%. Exact pairwise-angle curves are preferred for the main presentation.

Median normalized PR remains 0.917 for Lalo and 0.757 for Offenbach, derived from total standardized single-trial covariance. dPCA summaries retain nine primary recordings and distinguish condition-mean marginalization shares from held-out template R². No numerical correction to those results was indicated.

See issues_and_resolutions.csv for classifications, temporal_consistency.md for numerical cross-checks, test_diagnostics.md and test_failures.csv for every test failure, and figure_selection.md for main and supplementary figure paths. All new reports and corrected figures were written here. Original data, fitted archives and prior reports were preserved.

Reproduce with OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q --junitxml=results/presentation_audit/tests.xml followed by OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/23_presentation_audit.py. Redirect pytest output to tests.txt to refresh the full traceback log. Artifact-dependent failures require the documented missing prerequisites.

Verification completed with 17 affected tests passed. The full suite has 80 passed, 19 missing-legacy-artifact failures and 5 skips. The changed skip/failure count is explained in test_diagnostics.md.
