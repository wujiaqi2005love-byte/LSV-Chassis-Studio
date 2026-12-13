# Phase 5 — Paired surrogate benchmark

## Scope and reproduction

All labels are simulator outputs on assumed vehicle platforms. Phase 4 mixed structured designs and subspaces. This experiment draws new 12-dimensional points for all four platforms and runs both multi-load models at each point. Road seed 42 is common across designs, so the experiment does not measure generalization across road realizations.

From the project root with the ml extras installed, run

```bash
PYTHONPATH=src python3 scripts/phase5_data.py
PYTHONPATH=src python3 scripts/run_phase5.py
PYTHONPATH=src python3 scripts/phase5_operator.py
```

The first command stores atomic per-design JSON records under results/phase5/cache. Re-running reuses completed pairs keyed by platform, dynamics and metrics source, design mapping, road seed and normalized coordinates. The second checks the index and labels, then writes results/phase5/pilot. Stored joblib files contain a model, input and output order, and predictive scales. Load only trusted files. Model.predict takes two matrices in FACTORS and TARGETS order, returning the mean and raw spread. Use the separately saved sigma for the intervals evaluated here.

For the full run use the following commands. Budget 48,000 unique L2 evaluations before cache reuse plus fitting. The pilot is a subset. Keep pilot hyperparameters frozen for a confirmatory run, or reserve a fresh independent test set if tuning on pilot results.

```bash
PYTHONPATH=src python3 scripts/phase5_data.py --mode full
PYTHONPATH=src python3 scripts/run_phase5.py --mode full
PYTHONPATH=src python3 scripts/phase5_selection.py
```

## Methods

- Nested scrambled Sobol prefixes. Pilot uses train seed 5101 and 20 designs per platform. Test seed 12345 supplies 12 disjoint designs per platform. The full plan uses 10 training seeds, 20–1000 training points and 2000 fixed test points per platform. All models on a platform see identical splits. Coordinates are shared across platforms. Transfer tests therefore assess platform shift at familiar normalized training coordinates.
- Six objectives and nine signed constraints. RSM uses quadratic features with ridge shrinkage. RF uses 100 trees, XGB uses 70 rounds and MLP5 averages five two-hidden-layer networks. GPs share Matérn 5/2 ARD length scales across standardized outputs. PhysicsGP appends L1 responses to design inputs. ResidualGP and ResidualXGB predict L2 minus L1. AR1GP estimates a separate slope per response and models the residual conditional on available L1 evaluations. L1 itself is the baseline.
- Four-fold training-only out-of-fold RMS errors set constant Gaussian scales per response, with a small numerical floor. The nominal 90% bands are diagnostic. Their coverage is empirical and does not certify any individual design. Constant test targets have undefined R². The decision table uses all nine predicted residuals ≤ 1e-9 and reports false passes and rejections. Timing includes calibration in fit and adds L1 evaluation cost in with_l1_s. Timings depend on machine load.
- Transfer compares pooled versus local RF corrections on L1 features, falling back to L1 at zero local data. The OOD probe compares Mahalanobis distance, GP spread and MLP disagreement for ride prediction. The hull stress test moves a convex mixture of training features to the boundary of coordinate one while retaining its other features. These artificial feature vectors test detectors only. The unseen-platform test uses actual held-out simulation inputs.
- Full selection requires n=100 and ten seeds. Filter by mean coverage in [0.85,0.95], rank by median RMSE, and compare to the best via paired Wilcoxon. Use lower median inference cost including L1 for statistical ties. Check interpretability manually before deployment. No qualifying method means no selection.

## Pilot findings

The 128 paired designs comprise 80 training and 48 held-out evaluations. Fourteen held-out designs passed all L2 constraints. The first two numeric columns average platform-level ride results equally. The last two sum errors over the 48 designs.

| Method | Seat RMSE (m/s²) | 90% coverage | False pass | False reject |
|---|---:|---:|---:|---:|
| AR1GP | 0.00761 | 91.7% | 1 | 0 |
| ResidualGP | 0.00807 | 85.4% | 3 | 4 |
| ResidualXGB | 0.01576 | 91.7% | 3 | 4 |
| PhysicsGP | 0.02332 | 100% | 2 | 1 |
| MLP5 | 0.02869 | 100% | 4 | 1 |
| GP | 0.04206 | 100% | 3 | 0 |
| XGB | 0.06838 | 97.9% | 3 | 7 |
| L1 | 0.07578 | 93.8% | 1 | 12 |
| RSM | 0.08489 | 100% | 8 | 4 |
| RF | 0.10565 | 95.8% | 9 | 3 |

AR1GP merits more testing. It missed C2 on single-seat off-road test row 7 (zero-based). Keep the nonlinear verification step. All 40 serialized predictors were reloaded and checked against their saved test predictions. The fit and cross-validation process emitted 392 convergence warnings, including repeated fits. Review GP length-scale bounds and fit stability on larger training sets. The 70 missing R² entries correspond to constant test responses. No default model has cleared the full selection gate.

Average observed L2 evaluation time was 12.87 s under concurrent load. AR1GP prediction including L1 cost averaged 0.067 s per test point. At seven parallel workers, 48,000 pairs would take roughly 25 hours excluding fitting, thermal and scheduling effects. Current solver code uses CPU NumPy and Python. No GPU throughput was measured.

The pooled correction yielded ride RMSE 0.08629 with no target designs, worse than L1. With 10 local designs pooled and local RMSE were 0.02090 and 0.01898 respectively. With 20, they were 0.01975 and 0.01928. Transfer did not improve the ride average here. Mean hull-stress AUROC was 0.63 for GP, 0.95 for MLP5 and 0.94 for Mahalanobis. The corresponding unseen-platform results were 1.00, 0.92 and 1.00. L1 features include platform-specific offsets, so distinguishing platforms may be easy even when errors remain unpredictable.

The separate operator experiment used golf cart half-load body acceleration over one fixed obstacle. A design branch and Fourier-time trunk learned departures from the mean training trajectory. Held-out pooled RMSE fell from 0.1864 for the mean trace to 0.0870 m/s² for the network. This is a fixed-scenario coordinate predictor. Generalization to new road functions remains untested.
