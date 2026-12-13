# Technical Roadmap and Experimental Plan — AI-Driven Intelligent Chassis Design for Low-Speed Four-Wheeled Vehicles

| Item | Value |
|---|---|
| Document ID | LSV-CHASSIS-D00 |
| Revision | R0, 2026-12-12 |
| Status | Draft — requires engineering review and data-owner sign-off (§8) |
| Companion | [01_phase1_literature_review.md](01_phase1_literature_review.md) |

> **Data honesty rule (applies to all phases).** No in-house physical test data has been supplied yet. Every dataset is tagged with a `provenance` field ∈ {`SIM-L0`, `SIM-L1`, `SIM-L2`, `SIM-L3`, `SYNTHETIC-TRUTH`, `PHYSICAL-TEST`}. Only `PHYSICAL-TEST` may be called "measured". `SYNTHETIC-TRUTH` is a deliberately perturbed simulator used to *exercise* the calibration pipeline; results on it demonstrate the method, not real-vehicle accuracy.

---

## 1. Problem statement in engineering terms

Given a vehicle brief $\mathcal{B}$ (platform class, mass/CG ranges, payload range, use scenarios, cost cap, performance targets), find a **set** of chassis designs $\mathbf{x} = (\mathbf{x}_c, \mathbf{x}_d)$ — continuous variables $\mathbf{x}_c$ (spring rates, preload, damping coefficients, motion ratio, track, wheelbase, tyre pressure…) and discrete catalogue choices $\mathbf{x}_d$ (spring/damper/tyre part numbers, topology) — that solve

$$
\min_{\mathbf{x}\in\mathcal{X}} \; \mathbf{F}(\mathbf{x}) = \Big[\,\mathbb{E}_{s\sim\mathcal{S},\,m\sim\mathcal{M}} f_k(\mathbf{x}; s, m)\,\Big]_{k=1..K}
\quad \text{s.t.}\quad g_j(\mathbf{x}; s, m) \le 0 \;\; \forall s\in\mathcal{S}_{\text{safety}},\, m\in\mathcal{M}_{\text{extreme}}
$$

where $s$ = scenario (road/manoeuvre), $m$ = load case (curb / half / full / asymmetric). Objectives are averaged over nominal scenarios; **safety constraints must hold in the worst case** (not on average). Output: an approximated Pareto set with uncertainty, ranked component recommendations, and a physical validation plan.

---

## 2. System architecture (target state)

```mermaid
flowchart LR
  subgraph Inputs
    B["Vehicle brief and targets"]
    DB["Component DB: springs, dampers, tyres"]
    SC["Scenario library: ISO 8608 roads, obstacles, manoeuvres, soft soil"]
    T["Physical test logs"]
  end
  subgraph Physics["Physics fidelity ladder"]
    L0["L0 analytical: closed-form ride/roll/SSF"]
    L1["L1 linear 7-DOF + bicycle, frequency domain"]
    L2["L2 nonlinear full vehicle, time domain"]
    L3["L3 external MBD (Chrono / Adams), optional"]
  end
  subgraph AI["AI layer"]
    S["Surrogates: GP, XGB, RF, MLP-ensemble, MF-GP, residual"]
    UQ["UQ + OOD detection"]
    CAL["Calibration: parameters + discrepancy"]
  end
  OPT["Mixed-variable MOO: NSGA-II/III, MOBO, CMA-ES"]
  REV["Engineer review gate"]
  OUT["Pareto set, part recommendations, test plan, report"]
  B --> OPT
  DB --> OPT
  SC --> Physics
  Physics --> S
  T --> CAL
  CAL --> Physics
  S --> UQ --> OPT
  OPT -->|"active learning queries"| Physics
  OPT --> REV --> OUT
```

### 2.1 Fidelity ladder (declared definitions)

| Level | Content | Cost/eval (est.) | Role |
|---|---|---|---|
| **L0** | Closed-form: ride frequencies, damping ratios, static attitude, SSF, steady-state load transfer, understeer gradient, quarter-car RMS on white-velocity road (analytic) | µs | Feasibility screening, physics features, low-fidelity source |
| **L1** | Linear 7-DOF vertical model + linear bicycle/roll model; frequency-response × ISO 8608 PSD | ms | Fast mid-fidelity, MF source |
| **L2** | Nonlinear 7-DOF/10-DOF vertical + 4-wheel handling with load transfer; nonlinear springs (progressive, bump stops, preload), piecewise/digressive asymmetric dampers, tyre lift-off, Magic-Formula/brush tyres, Bekker–Wong soft soil; time integration on obstacles and random roads | 0.1–5 s | **"High fidelity" in all Phase 7 benchmarks** |
| **L3** | External MBD (PyChrono or licensed Adams/Car), only if available | min | Future validation level |
| **SYNTHETIC-TRUTH** | L2 + hidden perturbations (damper hysteresis/friction, bushing compliance, tyre stiffness bias, CG error) with measurement noise | 0.1–5 s | Stand-in for physical tests until real data arrive |

> ⚠ **Declared limitation.** Calling L2 "high fidelity" is a *project convention*. L2 is not validated against hardware. HF-call savings reported in Phase 7 are relative to L2, and only transfer to real MBD/test campaigns if the cost ratios and correlations hold — to be checked once L3/real data exist.

---

## 3. Phase plan

| Phase | Content | Key outputs (deliverable #) | Exit gate (go / no-go) |
|---|---|---|---|
| **1** | Literature, standards, software, patents; roadmap (this doc) | D1, roadmap | Engineering review of assumptions; data owners named |
| **2** | First-principles derivations and Python framework (L0–L2) | D2, D5 | Unit tests pass: energy conservation (undamped), analytical vs. numerical FRF error < 1 %, quarter-car closed-form RMS match, static equilibrium; convergence study |
| **3** | Performance metrics, scenario targets, constraints, Pareto framework | D3 (part) | Metric implementations verified on analytic cases; targets reviewed by engineers |
| **4** | Data schema, DoE, sensitivity analysis, test & calibration protocol | D4 | Schema validates on sample data; Sobol' indices converge (bootstrap CI width < 0.05) |
| **5** | Surrogate benchmark | D6 | Controlled benchmark complete; method choice justified by data |
| **6** | Mixed-variable MOO implementation and algorithm benchmark | D7 | Hypervolume convergence; constraint-feasible fronts on 4 platforms |
| **7** | Pipelines A–E benchmark, ablations, cross-platform transfer | D8, D10 | All numbers reproducible from `make reproduce`; statistics reported |
| **8** | Software prototype; deployment plan; roadmap for publications/patents | D3, D9, D11, D12 | Demo with engineer review gate; cost–benefit with stated assumptions |

**Deliverable map**: D1 review → `docs/01`; D2 theory → `docs/02`; D3 architecture → `docs/03`; D4 data/test protocol → `docs/04`; D5 framework → `src/lsvchassis/dynamics`; D6 → `src/lsvchassis/surrogates`; D7 → `src/lsvchassis/optim`; D8 → `experiments/`, `results/`; D9 → `app/`; D10 → `docs/10`; D11 → `docs/11`; D12 → `docs/12`.

---

## 4. Design space, objectives, constraints (initial; to be reviewed)

### 4.1 Design variables

| Symbol | Variable | Type | Initial range (⚠ ASSUMED, all platforms union) | Unit |
|---|---|---|---|---|
| $k_{f}, k_{r}$ | Spring rate front/rear (at spring) | cont. or catalogue | 10–120 | kN/m |
| $p_f, p_r$ | Spring preload | cont. | 0–30 | mm |
| $c^{c}_{f,r}, c^{r}_{f,r}$ | Low-speed compression/rebound damping | cont. or catalogue | 0.3–8 | kN·s/m |
| $v_{knee}$, $r_{hs}$ | Digressive knee speed, high-speed slope ratio | cont. | 0.05–0.3 / 0.2–1.0 | m/s / – |
| $MR_f, MR_r$ | Motion ratio (incl. inclination) | cont. (packaging-limited) | 0.5–1.0 | – |
| $T_f, T_r$ | Track width | cont. | 0.85–1.6 | m |
| $L$ | Wheelbase | cont. | 1.6–3.4 | m |
| $s_{bump}, s_{reb}$ | Suspension travel (jounce/rebound) | cont. | 40–250 / 30–200 | mm |
| $h_{gc}$ | Ground clearance | derived/cont. | 100–350 | mm |
| tyre ID | Tyre catalogue item (size, width, $K_t(p)$, $C_\alpha(F_z,p)$) | discrete | catalogue | – |
| $p_{tyre}$ | Inflation pressure | cont. (per tyre spec limits) | 0.3–2.5 | bar |
| ARB | Anti-roll bar rate (if fitted) | cont./discrete | 0–30 | kN·m/rad |
| topology | Front/rear suspension topology | categorical | {leaf-solid-axle, trailing-arm, strut, double-wishbone} | – |

Platform-specific sub-ranges are defined in §5. Mass, CG and inertia are **inputs (with uncertainty)**, not design variables, except battery placement studies (optional).

### 4.2 Objectives (minimize; scenario-weighted per platform)

1. $J_1$ Frequency-weighted body/seat vertical acceleration (ISO 2631-1 $W_k$, RMS and VDV)
2. $J_2$ Body pitch + roll angular RMS / peak on obstacles
3. $J_3$ RMS dynamic tyre load ratio $\sigma_{F_z}/F_{z,static}$ (road holding)
4. $J_4$ Handling: understeer gradient deviation from target + yaw-rate response time
5. $J_5$ Rolling resistance / energy per km (incl. soft soil for off-road platforms)
6. $J_6$ Component cost (catalogue prices) — ⚠ prices required from purchasing (DR-08)

### 4.3 Hard constraints (worst case over load and safety scenarios)

| ID | Constraint | Initial threshold (⚠ ASSUMED, to be replaced by standard/company values) |
|---|---|---|
| C1 | Suspension travel within envelope incl. bump-stop margin | max jounce ≤ $s_{bump}$ − 5 mm on design obstacle |
| C2 | No sustained wheel lift-off | $F_z > 0$ for ≥ 99 % of time on class C road; lift-off duration < 50 ms on obstacles |
| C3 | Static stability | $SSF = T/(2h_{CG}) \ge$ platform threshold (e.g., ≥ 0.9 sightseeing, laden) |
| C4 | Dynamic rollover | Load-transfer ratio $LTR = \lvert F_{zL}-F_{zR}\rvert/(F_{zL}+F_{zR}) < 0.9$ in J-turn / lane change at max speed |
| C5 | Braking stability | No rear-axle lock before front at μ = 0.3 and 0.8; pitch < limit |
| C6 | Ground clearance | Laden static clearance ≥ platform minimum |
| C7 | Packaging | MR, damper length/stroke from catalogue fit within mounting envelope |
| C8 | Tyre load & pressure | Static + dynamic load ≤ tyre load index at chosen pressure |
| C9 | Ride frequency spread over load cases | $f_s$ within engineer-specified band at curb and GVW |

---

## 5. Representative platforms (baseline definitions)

> ⚠ **All values below are ASSUMED placeholders** derived from public-domain order-of-magnitude knowledge of the vehicle classes, **not** from company drawings or cited datasheets. They will be replaced by DR-01 data. Results on these platforms demonstrate methodology only.

| Parameter | Golf cart (GC) | Sightseeing (SS) | Beach buggy (BB) | Single-seat off-road (SO) |
|---|---|---|---|---|
| Seats | 2 | 8–11 | 2 | 1 |
| Curb mass [kg] | 500 | 1200 | 550 | 600 |
| Max payload [kg] | 200 | 900 | 200 | 120 |
| Wheelbase [m] | 1.65 | 2.9 | 2.1 | 2.3 |
| Track F/R [m] | 0.88 / 0.98 | 1.30 / 1.30 | 1.40 / 1.40 | 1.60 / 1.55 |
| CG height curb [m] | 0.55 | 0.75 | 0.50 | 0.55 |
| Front / rear suspension | leaf or strut / leaf solid axle | strut / leaf solid axle | double wishbone / trailing arm | double wishbone / trailing arm, long travel |
| Travel J/R [mm] | 60/40 | 70/50 | 150/100 | 250/180 |
| Tyre (example class) | 18×8.50-8 turf | 155/80 R13 class | 25×10-12 ATV/sand | 30×10-14 ATV |
| Pressure [bar] | 1.4 | 2.5 | 0.6 | 0.9 |
| Max speed [km/h] | 24 | 30 | 50 | 70 |
| Key scenarios | turf, cart path, speed humps, 20 % slope | paved scenic roads, speed humps, kerbs, full/partial load, cornering | dry/wet sand, dunes, ripples | rough off-road, jumps, whoops, rocks |
| Dominant objectives | comfort, cost | comfort, rollover safety, load robustness | traction, impact, sinkage | impact absorption, handling, travel use |

---

## 6. Experimental plan

### 6.1 Phase 4 — DoE and sensitivity

* **Samplers compared**: Monte Carlo, LHS (maximin), scrambled Sobol', orthogonal array (L27/L81 on screened variables).
* **Metric**: space-filling (min distance, centred $L_2$ discrepancy) and downstream surrogate RMSE at equal $n$.
* **Global sensitivity**: Morris screening (all variables) → Sobol' first/total indices (Saltelli estimator, bootstrap CIs) on the reduced set, per platform and per objective. If SALib cannot be installed, an in-house Saltelli/Jansen estimator is implemented and verified on the Ishigami function (analytic indices).

### 6.2 Phase 5 — Surrogate benchmark (controlled)

| Factor | Levels |
|---|---|
| Models | Quadratic RSM; GP (ARD Matérn-5/2); RF; XGBoost; MLP deep ensemble (5); GP on physics features; residual GP/XGB on L0/L1 prediction (hybrid); AR1 multi-fidelity GP (L1→L2); DeepONet for time histories (feasibility study only) |
| Training size $n$ (L2 calls) | 20, 50, 100, 200, 500, 1000 |
| Outputs | Each objective/constraint metric (scalar); time-history for operator study |
| Repeats | 10 seeds (different DoE draws + model seeds) |
| Test set | 2000 independent Sobol' points per platform (fixed, seed 12345) |
| Metrics | RMSE, MAE, $R^2$, max error, NLL, 90 % interval coverage & width, training/inference time |
| Transfer | Leave-one-platform-out (train 3, test on 4th with $n_{new}$ ∈ {0, 10, 20, 50} target samples): fine-tune / MF-style / feature-based transfer vs. from-scratch |
| OOD | Mahalanobis / GP-variance / ensemble-disagreement scores; AUROC on designs outside training hull and on unseen platform |

**Decision rule** (pre-registered): the default surrogate for each output is the model with the best median RMSE at $n = 100$ whose 90 % coverage is within [0.85, 0.95]; ties (Wilcoxon $p > 0.05$) are broken by lower cost and higher interpretability. Deep models are selected only if they win under this rule.

### 6.3 Phase 6 — Optimizer benchmark

* Algorithms: NSGA-II, NSGA-III, MOBO (qNEHVI if BoTorch installable; else in-house GP + ParEGO/EHVI), CMA-ES on Chebyshev scalarizations, MOPSO, gradient-based SQP on smoothed L1/L2 (weighted-sum / ε-constraint), random search baseline.
* Mixed variables: integer-coded catalogue IDs with neighbourhood mutation; continuous relaxation + nearest-catalogue repair (compared); constraint handling by Deb's feasibility rules.
* Metrics: hypervolume (fixed reference point per platform), IGD+ vs. a **reference front** obtained from a large-budget union of all runs, feasible fraction, evaluations to 95 % of reference HV.

### 6.4 Phase 7 — Pipelines A–E

| Pipeline | Definition (as implemented) | HF (L2) budget |
|---|---|---|
| **A. Engineering rules** | Deterministic: target $f_s$ per platform/scenario, rear/front frequency ratio, target $\zeta$, choose $T$ by SSF, nearest catalogue parts; then 1–3 L2 checks with manual-style rule adjustments | ≤ 10 |
| **B. Physics + numerical opt.** | NSGA-II/III directly on L2 | 2 000 – 20 000 (reference) and equal-budget variant (300) |
| **C. Pure data-driven** | LHS on L2 → black-box surrogate (best from Phase 5 without physics features) → NSGA-II on surrogate → verify top designs on L2 | 300 |
| **D. Physics + AI coupled** | Physics features + residual surrogate over L0/L1 → NSGA-II → L2 verification | 300 |
| **E. Active-learning MF co-opt.** | MF-GP (L0/L1/L2), cost-aware hypervolume-improvement acquisition, batch queries, OOD-gated | 300 (+ cheap L0/L1 calls, cost-weighted) |

**Evaluation**: true (L2-evaluated) hypervolume of each pipeline's final recommended set; best-compromise design improvement vs. pipeline A per objective; constraint violations on L2 and on SYNTHETIC-TRUTH; HF calls; wall time; surrogate error at the recommended designs; cross-platform transfer (E with warm-start from other platforms vs. cold start).

**Ablations** (on D/E): − physics features; − multi-fidelity; − active learning (one-shot LHS); − UQ (mean-only acquisition); − OOD gate; − load-case robustness (nominal load only); continuous relaxation vs. native discrete handling.

**Statistics**: 10 seeds per cell; report median and IQR; Wilcoxon signed-rank (paired by seed) with Holm correction; effect sizes. Negative results are reported.

### 6.5 Reproducibility protocol

* Single entry point `make reproduce` / `python -m experiments.run --config configs/...yaml`.
* All configs YAML, versioned; seeds listed in config; `results/<run_id>/manifest.json` records git hash, package versions, host, config hash, provenance tags.
* Data in Parquet with schema version; raw L2 outputs cached by input hash.

---

## 7. Implementation plan & environment

* Python 3.13 (available), numpy/scipy/scikit-learn/pandas/matplotlib/torch/xgboost/lightgbm/optuna/pyarrow **installed**.
* **Not installed**: pymoo, BoTorch/GPyTorch, SALib, pycma, streamlit/plotly. Plan: request installation (requires network approval). **Fallback**: in-house NSGA-II/III, Saltelli estimator, CMA-ES (pure numpy), GP via scikit-learn, MF-GP via in-house AR1; UI via a static HTML/JS dashboard or matplotlib. Fallback implementations are validated on standard test problems (ZDT/DTLZ, Ishigami, Rosenbrock) before use.
* Package layout: see repository `README.md`.

---

## 8. Data that must be supplied by domain engineers (data requests)

| ID | Data | Why | Priority | Owner (to assign) |
|---|---|---|---|---|
| DR-01 | Per-platform: curb/GVW mass, axle loads, CG (x, y, z) at curb and laden, pitch/roll/yaw inertias (or CAD mass properties) | Every model | **Critical** | |
| DR-02 | Unsprung masses per corner; suspension topology drawings; hard points; motion ratio vs. travel | Ride, roll centres | **Critical** | |
| DR-03 | Tyre catalogue: size, load index, allowed pressure range, mass, price; **vertical stiffness vs. pressure** measurements | Tyre model | **Critical** | |
| DR-04 | Cornering stiffness / lateral force data (or permission for flat-plank / trailer test) | Handling | High | |
| DR-05 | Spring catalogue: rate, free length, max deflection, preload options, progressive curves, price | Discrete variables | **Critical** | |
| DR-06 | Damper catalogue: force–velocity curves (compression & rebound), stroke, lengths, price; dyno data if any | Discrete variables | **Critical** | |
| DR-07 | Packaging envelopes: damper mounting limits, max track/wheelbase per body, ground-clearance targets | Constraints | High | |
| DR-08 | Component costs and supplier lead times | Cost objective | High | |
| DR-09 | Historical test data: accelerometer logs, ride/handling results, failures, warranty claims (bottoming, broken springs) | Calibration, A baseline | High | |
| DR-10 | Current engineers' tuning rules and accepted targets per product line | Pipeline A, targets | High | |
| DR-11 | Operating scenarios: typical routes, obstacle sizes (speed-hump profiles), speeds, slopes, sand types | Scenario library | High | |
| DR-12 | Purchased copies of applicable standards (Z130.1, Z135, ROHVA 1, GB/T 21268-2014, target-market regulations) | Hard constraints | **Critical** for safety constraints | |
| DR-13 | Available CAE licences (Adams, CarSim, etc.) and test equipment inventory | L3, test plan | Medium | |
| DR-14 | Subjective ride ratings of existing vehicles (if any) | Map objective ↔ subjective | Medium | |

---

## 9. Assumption register (all UNVERIFIED until closed)

| ID | Assumption | Impact if wrong | Closure method |
|---|---|---|---|
| A-01 | Platform parameters in §5 are representative | Benchmarks not transferable to products | DR-01..03 |
| A-02 | Rigid body, small pitch/roll angles in L1; L2 allows larger angles but no frame flex | Ride error for long sightseeing frames (frame bending modes may be < 15 Hz) | Frame modal test / FE modal data |
| A-03 | Tyre vertical behaviour modelled as point-contact spring–damper + lift-off (L2 adds simple enveloping filter) | Obstacle response error | Cleat test comparison |
| A-04 | Damper F–v is velocity-only (no frequency/temperature dependence) in L2 | Underestimates hysteresis | Damper dyno at several frequencies |
| A-05 | Bekker–Wong parameters for sand from literature (Wong [R11] tables) | Soft-soil traction error | Bevameter or plate-sinkage test |
| A-06 | Occupant comfort evaluated at body/seat floor, seat transmissibility = 1 (optional seat model) | Comfort ranking may change | Seat-pad accelerometer test |
| A-07 | L2 is adequate "HF" for relative pipeline comparison | Overstated real-world savings | L3 / physical correlation |
| A-08 | Constraint thresholds in §4.3 | Unsafe or over-conservative designs | DR-12 + safety engineering review |
| A-09 | Driver inputs for handling are open-loop (step steer, sine, J-turn) | Misses closed-loop behaviour | Driver model in later phase |

---

## 10. Risk register

| ID | Risk | Likelihood | Mitigation |
|---|---|---|---|
| R-01 | Key optimisation/UQ libraries cannot be installed | Medium | Validated in-house fallbacks (§7) |
| R-02 | Real data never arrive or arrive late | High | SYNTHETIC-TRUTH testbed; clear labelling; plan remains executable |
| R-03 | L2 runtime too high for 10 seeds × 5 pipelines × 4 platforms | Medium | Vectorised integration, caching, coarse-to-fine dt with convergence check, parallel processes (10 cores) |
| R-04 | Surrogates fail on discontinuous constraints (lift-off, bump-stop) | High | Classify feasibility separately (GP classifier / XGB classifier), smooth indicators, constraint margins |
| R-05 | Over-trust of AI output | Medium | UQ, OOD gate, mandatory review gate, physical-validation plan per recommended design |
| R-06 | Patent infringement | Unknown | FTO by IP counsel before productisation |

---

## 11. Immediate next steps (Phase 2 start)

1. Engineering review of §4–§5 and §9 (assumptions); assign owners to DR-01…DR-14.
2. Approve installation of pymoo, SALib, pycma, BoTorch (or confirm fallback route).
3. Implement L0/L1 models with unit tests (quarter car → 7-DOF), then L2 nonlinear models, verification report `docs/02`.
