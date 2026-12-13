# Phase 3 — Performance and selection

The scenario profile selects road, speed, loads, seating and thresholds. The evaluator returns six minimization objectives and nine signed residuals. Positive residuals count toward CV, the sum of positive parts. Keep constraint signs when interpreting CV. The L1 spectral model screens candidates. L2 checks selected designs in nonlinear simulations. Neither provides physical validation.

| Platform | L1 feasible / 256 | Feasible front | Baseline L2 CV | Selected L2 CV |
|---|---:|---:|---:|---:|
| Golf cart | 20 | 18 | 2.0282 | 0 |
| Sightseeing | 6 | 6 | 0.8454 | 0 |
| Beach buggy | 30 | 20 | 0.9688 | 0 |
| Single-seat off-road | 0 | 0 | 0.5976 | 0.0842 |

Source files are in results/phase3. The driver draws 256 scrambled Sobol points per platform using seeds 100–103 in table order. It ranks by feasibility and nondominance, then uses weighted Chebyshev distance to the ideal for the L2 check at seed 42. The off-road front of size one in the JSON is a fallback. Exclude it from feasible-front comparisons. Its L2 seat RMS increases from 1.4423 to 2.1035 m/s² despite lower CV.

The objectives cover weighted seat acceleration, attitude and impact, dynamic tire load, handling, energy and mobility, and assumed parts cost. The constraints cover travel, lift-off, static stability, dynamic load transfer, brake sequence, clearance, packaging, tire load and ride frequency. See src/lsvchassis/metrics/evaluator.py for units and aggregation and scenarios.py for thresholds. Review thresholds, passenger positions, road classes and load cases with engineers before accepting this phase.
