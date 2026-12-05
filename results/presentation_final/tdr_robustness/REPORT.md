# TDR robustness and prospective switching readouts

## Geometry

subject,population,variant,n,positive,median,q25,q75,intervals_positive,intervals_negative,min_valid_bootstraps,directional_sign_p,inference
Lalo,good_mua,primary,19,16,11.534210359630642,9.337044803940866,20.331229198467952,8,0,176,0.0022125244140625,Exploratory one-sided sign test assumes independent exchangeable recordings within animal; no animal-population inference
Lalo,good_mua,tokens_duration_adjusted,19,17,12.822481042224432,8.515915204941901,21.259620902775666,3,0,176,0.0003643035888671875,Exploratory one-sided sign test assumes independent exchangeable recordings within animal; no animal-population inference
Offenbach,good_mua,primary,24,24,35.878254905612664,24.66446796558242,50.874265604570596,18,0,41,5.960464477539063e-08,Exploratory one-sided sign test assumes independent exchangeable recordings within animal; no animal-population inference
Offenbach,good_mua,tokens_duration_adjusted,24,23,25.270475421991243,19.72743133242775,30.57112909424673,11,0,41,1.4901161193847656e-06,Exploratory one-sided sign test assumes independent exchangeable recordings within animal; no animal-population inference


These are matched full-fit angular contrasts on the same trial and unit sets, under original and joint token/duration-adjusted regression designs. Positive values indicate closer actor-outcome alignment with SE. The CSV separates median and interquartile range across recordings from within-recording paired episode-bootstrap intervals. Successful draws can be fewer than 200; low counts and failed resamples qualify interval stability. Original full-fit count/rank and nonzero coefficient gates are retained. successful_geometry_folds records generalization feasibility separately; a fitted direction's existence does not certify encoding strength. Static angle tables do not archive full coefficient norms, so none are invented.

The directional sign p-values are exploratory one-sided exact binomial tests of positive versus negative recording contrasts. They assume independent, exchangeable recording signs within each animal. Repeated sessions may share neurons, task context or behavioral sequences, and dates can be paired across animals. Consequently those p-values cannot establish an animal-population effect. No pooled 43-independent-subject test was performed. Geometry is descriptive observational encoding and does not establish causal integration.

The good-only sensitivity uses matched recording point estimates in population_sensitivity.csv. Quality-specific neural metrics differ. All underlying source interval distributions and adjusted variants remain available unchanged. Token counts and duration are behavioral confounds or downstream quantities, so adjustment cannot uniquely isolate a causal outcome signal.

## Prospective prediction

subject,recordings,test_trials,delta_auc,logloss_improvement,positive_auc
Lalo,6,1964.0,0.004288671990535287,0.0015066166314818275,3
Offenbach,8,2920.0,0.0043674515897512145,-0.005862000903939485,6


Candidate recordings total 43 primary static-TDR eligible sessions. prediction_results.csv records eligibility and sample size for every candidate; sessions/<recording>/folds.csv gives the precise failure at every attempted forward block, including inner axis failures. This stricter procedure can score a smaller cohort than released prediction. Baseline and augmented models always use identical training labels, cross-fitted training rows and test rows.

The earlier released median incremental AUC was subject,incremental_auc
Lalo,-0.01642555756479791
Offenbach,-0.0061507936507936845


Earlier predictions were restricted to unrewarded trials, used current choice/role/tokens, fixed C=1, and used the same training observations for the neural axis and readout. This extension adds reward and past outcomes/choices, tests all certified outcomes, uses inner cross-fitted training projections and train-selected regularization. Its evaluated cohort and readout definition differ. matched_previous_predictions.csv compares old and new probabilities on intersecting original test rows where both exist. It controls scored cases, while axis/readout training and predictors still differ. No discrepancy is interpreted as improved science merely because a sign changes.

Figure C uses regularized coefficients from the last eligible outer training fit. Green is the mean neural-SE slope across the role coding, and purple is its interaction with centered role (observer −1, actor +1). Actor and observer slopes in this parameterization are main ± interaction. Coefficients are per one training SD of the neural projection, with other variables held fixed. These associations are conditional on estimated projections and chosen regularization and cannot be equated with held-out predictive improvement. Their intervals omit axis-estimation and hyperparameter-selection uncertainty. Open markers avoid portraying them as established significance.

## Reproduction and artifacts

    OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/29_tdr_robustness.py all
    OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/29_tdr_robustness.py plot

Script 28 is already the full-feedback PCA generator. Script 29 keeps fitting separate from rendering. Figures A, B and C are SVG and 300 dpi PNG. Numerical tables, per-session folds/probabilities/bootstrap draws/coefficients/calibration and exact exclusions accompany them. Data come exclusively from the corrected release; raw archives and older presentation caches are unnecessary. tests.txt records the regression tests.

## Role-specific held-out changes

subject,role,delta_auc,logloss_improvement
Lalo,0,0.0023042206966691348,-0.0017434578744006668
Lalo,1,0.001470396832587595,0.004871746972687829
Offenbach,0,0.0005282706883990018,-0.0016786694408877367
Offenbach,1,-0.0020307035440076393,-0.005278593152227423

These role-stratified medians describe the same held-out predictions; they are not an interaction significance test. Class counts and per-recording role metrics are in prediction_by_role.csv. Coefficient intervals in Figure C are conditional associations and do not establish a reliable actor/observer difference.

The new procedure scores 14/43 candidate recordings (6 Lalo, 8 Offenbach) and excludes 29 from prediction. It yields 1,964 Lalo and 2,920 Offenbach held-out trial forecasts. Full causal biological interpretation remains unsupported. Small incremental AUCs and mixed log-loss changes do not establish a consistent predictive benefit. The favorable AUC medians differ from the earlier negative medians because the evaluated cohorts, outcomes, predictors and fitting procedure differ.

## Conditional neural coefficients

subject,coefficient,estimated_recordings,median,conditional_interval_above_zero
Lalo,interaction_coefficient,4,0.20384163751841722,3
Lalo,se_coefficient,6,0.15608168970330227,2
Offenbach,interaction_coefficient,7,0.11044867704149533,0
Offenbach,se_coefficient,8,0.16176358970178462,2

Interaction estimates exist in four Lalo and seven Offenbach recordings. Three Lalo interaction intervals are above zero under this conditional procedure; none of the seven Offenbach interaction intervals is. These are shrinkage-dependent, uncorrected conditional summaries that omit neural-axis estimation uncertainty. They do not establish an animal-level role difference. A missing interaction imposes a shared neural slope and supplies no evidence about actor versus observer contributions.

Regularization sensitivity uses median fold-level AUC differences, a different estimand from pooled held-out AUC. 4 of 14 evaluated recordings change the sign of that fold-median difference across the four C values.

Geometry point contrasts remain positive in 40/43 primary fits and 40/43 adjusted fits. Paired within-session intervals lie wholly above zero in 26/43 and 14/43, respectively; requiring at least 150 valid draws leaves 24 and 12 such intervals. Low-resample intervals require special caution. The descriptive animal medians are +11.534° and +35.878° before adjustment, versus +12.822° and +25.270° after adjustment.

Appropriate presentation claims are a mostly positive descriptive angular asymmetry, sensitivity of conditional interval support to behavioral adjustment, and small mixed held-out prediction changes in the strict eligible cohort. These data do not establish causal evidence integration, a consistent neural predictive benefit, or an animal-population effect.

Matched good-only and good+MUA comparisons have identical original neural trial rows and nested unit identities, verified from model archives. Population sign changes occur in 4/39 matched primary recordings.
