# Phase 4 — L1 pilot and calibration protocol

## Reproduce

Run the Phase 4 command in README from the repository root. The run replaces the generated tables in results/phase4. Preserve a copy before changing configs/phase4.yaml. The manifest records software versions, platform seeds, source and configuration hashes, row counts and convergence flags. An unborn Git branch has a null revision.

## Records

Each platform Parquet file uses schema lsv.l1.v1 and source SIM-L1. The key is (platform, batch, row). Coordinates map through src/lsvchassis/doe/design.py in the same order as Phase 3. Front and rear spring, damper and pressure factors are independent. Track, jounce and preload each couple the axles. A coordinate of 0.5 is a design midpoint and generally differs from the nominal vehicle. All six objectives, nine signed residuals and CV are stored. Validation runs before writing and after reading. Keep split assignments by design across batches when reusing data.

## Experiment

1. Eight Morris paths of 13 points change one normalized coordinate at a time by ±2/3. Report mean absolute slope and signed slope standard deviation. For each varying objective, CV and positive part of each violated constraint, keep the factor with the largest mean absolute slope. Take the union. This heuristic can miss interactions.
2. Fix remaining factors at 0.5. Draw 64 scrambled pairs in twice the retained dimension. Saltelli rows are ordered A, B, then one A block with each successive column replaced from B. Estimate centred Saltelli first-order and Jansen total indices. Resample paired rows 500 times for percentile 95% intervals. These are exploratory bootstrap diagnostics for a dependent quasi-random design. Check independent scrambles before relying on rankings. Leave constant-output indices undefined and fail the gate for missing intervals. Keep finite-sample estimates outside [0,1] visible.
3. Compare MC, best minimum distance among 32 Latin hypercubes, truncated scrambled Sobol and a ternary strength-two L27 array. Set oa_power to 4 for L81. Each method fits an affine least-squares model per output. Report centred discrepancy, minimum Euclidean distance and RMSE in original output units on the same 64 independent holdout points. Compare within each platform and output. A single seed and a linear model cannot establish a general sampler winner.
4. Do not interpret pooled counts as probabilities. The batches are structured, and all except Morris cover only a subspace. Increase sobol_power in stages and repeat with new seeds. The gate requires every interval width below 0.05. Check the full design space for feasibility separately.

## Physical data and calibration plan

- Request platform revision, corner weights at each payload, geometry, spring curves, damper force versus velocity by direction and temperature, and tire load versus deflection at recorded cold pressures. Record units, sensor IDs, calibration dates, uncertainty, time base and raw-file checksum.
- Before testing, have the responsible engineer approve operating limits, course, payloads, instrumentation and stop criteria. Record repeated runs with synchronized road profile, speed, seat and body acceleration, wheel loads and suspension displacement. Flag clipping, missing samples and timing drift. Preserve raw traces.
- Reserve entire vehicles or road and payload combinations for validation before fitting. Estimate component parameters from bench data first. Fit remaining identifiable parameters to synchronized traces with uncertainty-weighted residuals and documented bounds. Report held-out RMS, peaks, frequency response, residual bias, repeat scatter and constraint classification errors against pre-agreed tolerances.
- Keep physical traces separate from this L1 schema. Only instrumented observations may carry PHYSICAL-TEST. Predictions retain simulator provenance after calibration. Require independent review before part selection.

## Pilot results

The run includes 3,472 SIM-L1 records, including 104 Morris points per platform. The table excludes Morris from the feasibility counts. The final column gives the lowest seat acceleration RMSE (m/s²) for a 27-point fit on this split.

| Platform | Retained factors | Feasible / reduced rows | Widest 95% interval | Best J1 fit |
|---|---:|---:|---:|---|
| Golf cart | 9 | 78 / 876 | 0.934 | L27 0.0140 |
| Sightseeing | 8 | 15 / 812 | 1.212 | L27 0.0102 |
| Beach buggy | 7 | 112 / 748 | 0.856 | Sobol 0.0160 |
| Single-seat off-road | 5 | 0 / 620 | 0.906 | L27 0.0182 |

No platform cleared the 0.05 gate. Rear low-speed damping had the largest Morris mean absolute slope for seat acceleration across all four platforms. This identifies a candidate for further testing without indicating which direction to adjust. The off-road L1 lift-off residual was positive in every reduced row. Dynamic tire load also exceeded its limit in 257 rows.

## Off-road model disagreement

The follow-up script writes offroad_check.csv. At seed 42 the minimum, middle and maximum L1 C2 cases gave L2 C2 residuals of −0.0421, +0.0947 and +0.0947 respectively. The minimum case (offroad_single.parquet, batch Sobol, zero-based row 17) had L1 C2 +0.5468 but passed all nine L2 checks at seeds 42 through 46. These runs vary the random road while retaining the same obstacle and assumed vehicle. They do not establish a real-world pass rate.

L1 estimates obstacle unload duration from front tire deflection. L2 counts consecutive loss-of-contact samples on the road and obstacle. Separate the random-road fraction and obstacle duration in the next calibration study. Retain borderline candidates for L2 review before using C2 to reject designs. Preserve this case as a regression example and use fresh designs for an independent comparison.
