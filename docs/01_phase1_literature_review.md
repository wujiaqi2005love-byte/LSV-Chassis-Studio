# Phase 1 — State-of-the-Art Review: Chassis Design, Suspension Matching and AI-Aided Design Optimization for Low-Speed Four-Wheeled Vehicles

| Item | Value |
|---|---|
| Document ID | LSV-CHASSIS-D01 |
| Phase | 1 of 8 |
| Revision | R0 (initial issue), 2026-12-12 |
| Status | Draft for engineering review |
| Scope | Literature, standards, software, patents; implications for system design |

---

## 0. How to read this document (citation integrity policy)

Every reference in §11 has a **verification status**:

| Tag | Meaning |
|---|---|
| **[V]** | Title, authors, venue, year and DOI/identifier were checked against an online bibliographic source during this review (2026-12-12). |
| **[K]** | Standard reference known to the team (textbook / seminal paper). Bibliographic data given from team knowledge; **DOI/ISBN must be re-checked before external citation**. |
| **[P]** | Patent: number and title from a Google Patents search result. **Claims have NOT been read in full** — a freedom-to-operate (FTO) review by IP counsel is required. |

Numerical "typical values" quoted in this review (e.g., ride frequencies, damping ratios) are **engineering rules of thumb from textbooks**, not company data. They are flagged `⚠ RULE-OF-THUMB` and will be replaced by in-house measurements when available.

Two corrections caught during verification are recorded for transparency: the DOI of Rhyne (2005) is `10.2346/1.2174340` and that of Thoresson et al. (2009, Part 1) is `10.1016/j.mcm.2009.07.011` (both differ from the team's initial recollection), and the Mastinu–Gobbi–Miano book DOI ends in `-4`. This is why all [K] entries must be re-checked.

---

## 1. Executive summary

1. **The physics of passive suspension matching is mature** (Gillespie [R1]; Milliken & Milliken [R2, R3]; Dixon [R8]; Sharp & Crolla [R14]). What is *not* mature is the **systematic, data-efficient transfer** of that knowledge across many low-volume, highly varied vehicle variants — which is exactly our business problem.
2. **Low-speed four-wheeled vehicles (LSVs) differ from passenger cars in ways that change the modelling priorities**: (a) payload can be a large fraction of curb mass, so sprung-mass natural frequency and attitude change strongly with load; (b) the excitation is dominated by **discrete obstacles** (speed humps, kerbs, roots, ruts) rather than stationary random roughness because the temporal frequency of road roughness scales with speed; (c) high CG-to-track ratios (sightseeing vehicles) make **rollover/tip-over** the dominant safety constraint; (d) soft-soil terramechanics (beach buggy, off-road) dominates traction and rolling resistance; (e) tyre models parametrized for passenger cars are rarely available for 8–14 in. turf/ATV tyres; (f) many platforms use solid axles, leaf springs, or simple trailing arms. See §8.
3. **Surrogate-based multi-objective optimization (MOO) of suspensions is well established academically** (GA/NSGA-II + Kriging/response surfaces over multibody models) and is industrially productized (modeFRONTIER, HEEDS, Isight, optiSLang, HyperStudy). **Multi-fidelity** surrogates for suspension design are an active 2023–2025 topic (Xue–Gobbi–Matta [R40]; Lee & Kang [R41]).
4. **Evidence gap**: we found **no peer-reviewed controlled benchmark** that compares physics-only, data-only, hybrid and active-learning multi-fidelity pipelines *across several distinct LSV platforms* with transfer learning. This is the main research contribution opportunity (and a publication/patent opportunity, §10).
5. **Practical conclusion for the architecture**: a **fidelity ladder** of in-house physics models (analytical → linear 7-DOF frequency domain → nonlinear time-domain full vehicle) plus **Gaussian-process-centred** surrogates (with tree ensembles and MLP ensembles as benchmarked alternatives) and **physics-derived features** is the lowest-risk path. Deep neural operators and PINNs are included as benchmarked candidates but are *not* assumed superior (small-data regime, tabular inputs).
6. **No real in-house test data exist yet.** All Phase 2–7 results will be produced on simulation and explicitly labelled synthetic data until engineers supply the measurements listed in the roadmap (doc D00, §8).

---

## 2. Conventional OEM workflow for suspension matching and chassis calibration

### 2.1 Process structure

The industrial process described in chassis-engineering texts (Reimpell et al. [R6]; Blundell & Harty [R9]; Heißing & Ersoy [R7]) follows a V-model:

```
Vehicle targets (ride, handling, safety, cost)
  └─ cascade to system targets (axle ride rate, roll stiffness distribution, damping ratio, kinematics)
       └─ cascade to component specs (spring rate, damper force–velocity curve, bushings, tyre spec)
            └─ CAE verification (K&C, MBD, ride/handling simulation)
                 └─ prototype → K&C rig test, 4-post shaker, proving-ground ride & handling
                      └─ subjective + objective tuning loops (dampers, ARB, bump stops)
                           └─ sign-off, release
```

Key observations relevant to us:

* **Target cascading** is done with *simple* models (quarter car, bicycle model, steady-state load transfer). Expensive MBD is used to verify, not to search. This supports our use of a fidelity ladder.
* **Damper tuning remains largely empirical** and is performed late on prototypes with valve-shim changes [R8]. A "damper catalogue + parametric F–v curve" representation is therefore the right abstraction for component selection.
* **Subjective rating** (1–10 scales) remains important in OEM sign-off; objective metrics correlate imperfectly. Our system must keep an engineer review gate and support subjective-score import.

### 2.2 Classical engineering calculations (spring and damper)

Definitions used throughout (to be derived formally in Phase 2):

* **Installation (motion) ratio** $MR = \dot{x}_{\text{spring/damper}}/\dot{z}_{\text{wheel}}$, including damper inclination $\theta$ from vertical for a simple strut: $MR \approx (d_{\text{damper}}/d_{\text{wheel}})\cos\theta$.
* **Wheel rate** $K_w = k_s\,MR^2$; **wheel damping** $C_w = c_d\,MR^2$ (linearised).
* **Ride rate** (spring in series with tyre) $K_R = \dfrac{K_w K_t}{K_w + K_t}$.
* **Sprung natural frequency** $f_s = \dfrac{1}{2\pi}\sqrt{K_R/m_s}$; **unsprung (wheel-hop) frequency** $f_u \approx \dfrac{1}{2\pi}\sqrt{(K_w+K_t)/m_u}$.
* **Damping ratio** $\zeta = C_w / (2\sqrt{K_w m_s})$.
* **Static deflection** $\delta_{st} = m_s g / K_R$, so $f_s \approx \dfrac{1}{2\pi}\sqrt{g/\delta_{st}} \approx 0.5/\sqrt{\delta_{st}[\text{m}]}$ Hz.

`⚠ RULE-OF-THUMB` (Gillespie [R1], Milliken [R2], Dixon [R8]):

| Quantity | Comfort-oriented | Sporty / performance | Note |
|---|---|---|---|
| Sprung ride frequency | ≈ 1.0–1.5 Hz | ≈ 1.5–2.5 Hz | Human sensitivity to vertical vibration peaks ≈ 4–8 Hz (ISO 2631-1 [S1]). |
| Rear/front frequency ratio | rear ≈ 10–20 % higher | similar | "Olley flat-ride" heuristic, see §3. |
| Damping ratio (body mode) | ≈ 0.2–0.35 | ≈ 0.4–0.7 | Compromise ride vs. body control. |
| Rebound / compression force at equal speed | rebound > compression (asymmetric) | — | Asymmetry ratio is damper-specific; must come from supplier F–v data. |
| Wheel-hop frequency | ≈ 10–15 Hz (cars) | — | **Likely lower for LSVs with soft low-pressure tyres** → must be measured. |

These rules were developed for passenger cars; their validity for LSVs is an **open question to be tested in Phase 3/7**, not an assumption.

### 2.3 Front-rear suspension coordination (mathematical principles)

1. **Bounce–pitch coupling** (Gillespie [R1], Ch. 5; Milliken & Milliken *Chassis Design* [R3], Olley's notes). For a rigid body with mass $m$, pitch inertia $I_y = m r_y^2$, front/rear ride rates $K_f, K_r$ at distances $a, b$ from the CG:
   $$\begin{bmatrix} m & 0\\ 0 & I_y\end{bmatrix}\begin{bmatrix}\ddot z\\ \ddot\theta\end{bmatrix} + \begin{bmatrix}K_f+K_r & K_r b - K_f a\\ K_r b - K_f a & K_f a^2 + K_r b^2\end{bmatrix}\begin{bmatrix} z\\ \theta\end{bmatrix} = \mathbf{0}$$
   Bounce and pitch decouple when $K_f a = K_r b$. The **dynamic index** $DI = r_y^2/(ab)$ governs whether front and rear can be treated as independent quarter-cars ($DI \approx 1$). Short-wheelbase LSVs with batteries/passengers far from the CG may deviate from $DI \approx 1$ — **must be computed per platform**.
2. **Wheelbase filtering**: the rear wheel sees the front input delayed by $\tau = L/v$. At low $v$ the delay is long, so pitch excitation frequencies $f = v/L, 3v/(2L), \ldots$ fall in the body range; the flat-ride heuristic is *speed-dependent*, which matters for 15–40 km/h vehicles.
3. **Roll stiffness distribution** $\lambda_f = K_{\phi f}/(K_{\phi f}+K_{\phi r})$ and the **lateral load transfer distribution** set the understeer balance via tyre load sensitivity (Milliken [R2]). Front-biased roll stiffness → more understeer. Steady-state lateral load transfer on an axle: $\Delta F_{z,i} = \dfrac{m a_y}{T_i}\left(\dfrac{h_{\text{rc},i}\, m_i}{m} + \lambda_i h'\right)$ (roll-centre and elastic parts; derived in Phase 2).
4. **Load-dependent matching**: with large payload/curb ratios, a constant spring rate gives a large swing in $f_s$ ($f_s \propto 1/\sqrt{m_s}$). Progressive springs, helper springs, bump-stops and preload are the classical remedies — they must be treated as design variables, and the frequency targets evaluated at *both* curb and GVW.

### 2.4 Effects of tyre size, inflation pressure, and track width

| Variable | Effect on hard surface | Effect on soft soil | Source |
|---|---|---|---|
| Inflation pressure ↑ | Vertical stiffness $K_t$ ↑ (≈ linear in pressure plus a carcass term), rolling resistance ↓, contact patch ↓, cornering stiffness typically ↑ then saturates | Sinkage ↑, motion resistance ↑, traction ↓ | Rhyne [R12]; Pacejka [R4]; Wong [R5, R11] |
| Tyre diameter ↑ | Better obstacle envelopment, lower rolling resistance | Lower sinkage and motion resistance | Wong [R5, R11]; Bekker [R33] |
| Tyre width ↑ | Higher lateral grip; higher unsprung mass and cost | Lower ground pressure, better flotation | Wong [R11] |
| Track width ↑ | Static stability factor $SSF = T/(2h)$ ↑ (rollover resistance), lateral load transfer ↓ | — | Gillespie [R1]; NHTSA SSF |
| Wheelbase ↑ | Pitch ↓, turning radius ↑, ramp break-over ↓ | — | Gillespie [R1] |

LSV-specific note: **tyre data (vertical stiffness vs. pressure, cornering stiffness, Magic-Formula coefficients) for golf/turf/ATV tyres are rarely published.** This is the most critical data gap (roadmap D00 §8, items DR-03/04).

---

## 3. Mathematical modelling literature (to be developed in Phase 2)

| Model | Key references | Purpose in our system |
|---|---|---|
| 1-DOF and 2-DOF quarter car | Gillespie [R1]; Jazar [R10]; Hrovat [R15] | Fast L0 targets; analytical ride/road-holding trade-off; analytic optima (Gobbi & Mastinu [R16]) |
| Half-car pitch / roll | Gillespie [R1]; Milliken [R3] | Bounce–pitch decoupling, wheelbase filtering, roll gradient |
| 7-DOF full vehicle (vertical) | Jazar [R10]; Els et al. [R17] | Main ride model (L1 linear, L2 nonlinear) |
| Longitudinal & lateral dynamics (bicycle → 4-wheel with load transfer) | Rajamani [R13]; Milliken [R2]; Pacejka [R4] | Steering response, braking stability, rollover |
| Nonlinear tyres: Magic Formula, brush, Dugoff | Pacejka & Bakker [R19]; Pacejka [R4]; Dugoff et al. [R20] | Combined slip, saturation; low-speed relaxation-length formulation needed (Pacejka [R4], Ch. 7–9) |
| High-frequency / obstacle tyre models: FTire, rigid-ring | Gipser [R21]; Pacejka [R4] | Beyond our scope initially; obstacle enveloping handled by a simplified radial-spring / effective-profile model |
| Nonlinear damper (piecewise / digressive / hysteretic) | Dixon [R8]; Duym (SAE) [K] | Catalogue F–v curves, asymmetry |
| Soft-soil terramechanics: Bekker pressure–sinkage, Janosi–Hanamoto shear, Wong–Reece | Bekker [R33]; Wong [R11]; Wong & Reece [R34] | Beach buggy / off-road traction, rolling resistance |
| Road roughness | ISO 8608 [S2] | Stationary random inputs, class A–H |

Validity caveat for LSVs: the classical slip definitions $\kappa = -(V_x - \Omega R_e)/V_x$ and $\alpha = \arctan(V_y/V_x)$ become singular as $V_x \to 0$; low-speed manoeuvring and parking-speed simulations need a transient (relaxation-length) tyre formulation [R4].

---

## 4. Multibody dynamics (MBD) in chassis development

* **Commercial**: MSC/Hexagon **Adams/Car**, Dassault **Simpack**, FunctionBay **RecurDyn**, Altair **MotionSolve**, Siemens **Simcenter 3D Motion / Amesim**, **CarSim** (Mechanical Simulation; lumped-parameter "VS" models), **IPG CarMaker**, **VI-grade**, MathWorks **Vehicle Dynamics Blockset / Simscape Multibody**.
* **Open source**: **Project Chrono / Chrono::Vehicle / PyChrono** (template-based wheeled vehicles, deformable terrain: SCM, granular) [R22, R23]; **OpenModelica** VehicleInterfaces/PlanarMechanics; **MuJoCo** (not vehicle-specific).
* Blundell & Harty [R9] is the standard text for MBD vehicle-model building (K&C, bushings, tyre interfaces).

**Assessment for our company** (to be confirmed by engineers — what licences exist?):

| Option | Fidelity | Cost | Python integration | Soft-soil | Recommendation |
|---|---|---|---|---|---|
| In-house Python lumped models (7–14 DOF) | Medium | Low | Native | Via Bekker–Wong semi-empirical | **Phase 2–7 core** (L0–L2) |
| Project Chrono (PyChrono) | High | Free (BSD-3) | Good | SCM deformable terrain | **Candidate L3** after Phase 7; install/compile risk |
| Adams/Car, Simpack, CarMaker | High | Licence-dependent | Batch/scripting | Limited / add-ons | Use if company already holds licences; wrap via file I/O |

---

## 5. AI surrogate models in automotive engineering

### 5.1 Method families

| Family | Key reference | Strengths | Weaknesses for our setting |
|---|---|---|---|
| Polynomial response surface (RSM) | Myers et al. [R25]; Forrester et al. [R26] | Interpretable, very small data | Poor for strong nonlinearity / constraints (lift-off, bump-stop contact) |
| Gaussian process / Kriging | Rasmussen & Williams [R27]; Jones et al. (EGO) [R28] | Calibrated uncertainty, small data, natural for BO and multi-fidelity | $O(n^3)$; degrades above ~20–30 inputs without structure (KPLS [R30]) |
| Random forest | Breiman [R31] | Robust, little tuning, handles discrete inputs | Piecewise constant; extrapolation poor; UQ crude |
| Gradient boosting (XGBoost) | Chen & Guestrin [R32] | Strong tabular accuracy at moderate n | Needs more data than GP; no native calibrated UQ |
| MLP / deep ensembles | Lakshminarayanan et al. [R35] | Scales to large n, multi-output, transfer via fine-tuning | Data hungry; uncertainty requires ensembles |
| Physics-informed ML (PINN, hybrid/residual, physics features) | Raissi et al. [R36]; Karniadakis et al. [R37] | Embeds physics, extrapolates better | PINNs for parametric design maps are immature; **hybrid residual learning** is the practical variant |
| Multi-fidelity (AR1 co-kriging, NARGP, MF-NN) | Kennedy & O'Hagan [R38]; Forrester et al. [R29]; Perdikaris et al. [R39] | Exploits cheap models; fewer HF calls | Requires correlated fidelities |
| Neural operators (DeepONet, FNO) | Lu et al. [R42]; Li et al. [R43] | Map road-profile *functions* → response *time histories* | Needs thousands of trajectories; benefit over L1/L2 physics unclear for our scale |

### 5.2 Suspension-specific surrogate / MOO literature (verified examples)

* **Gobbi & Mastinu (2001)** [R16]: closed-form expressions for the RMS responses of passively suspended vehicles on random roads and analytical multi-objective optimization — a valuable **L0 fidelity level** and a benchmark for our solvers.
* **Els, Theron, Uys & Thoresson (2007)** [R17]: experimentally quantify the ride–handling compromise for off-road vehicles; supports defining separate ride/handling suspension states — relevant to the beach buggy and off-road platform.
* **Thoresson, Uys, Els & Snyman (2009)** [R18]: gradient-based approximation optimization of off-road suspension with a full-vehicle model — evidence that **gradient-based methods with approximations are competitive** when simulations are noisy/expensive.
* **Baumal, McPhee & Calamai (1998)** [R24]: early GA-based suspension design optimization.
* **Mastinu, Gobbi & Miano (2006)** [R44]: book on optimal design of complex mechanical systems with vehicle applications (multi-objective, Pareto, sensitivity).
* **Xue, Gobbi & Matta (2023)** [R40]: multi-fidelity surrogate-based optimal design of road-vehicle suspension systems (analytical + multibody fidelities) — **closest prior art to our pipeline E**.
* **Lee & Kang (2024 arXiv / 2025 journal)** [R41]: multi-fidelity neural-network-based suspension mechanism recommendation system — closest prior art to our "component recommendation" module (focuses on kinematic hard points, passenger car).
* **Bayesian-optimization in suspension**: kinematics design of a MacPherson suspension via BO (IEEE Trans. Cybernetics) [R45]; experimental automatic calibration of a semi-active suspension controller via BO (Control Eng. Practice) [R46].

**Gap**: none of the above targets multiple LSV platforms, catalogue-discrete parts, soft soil, *and* sim-to-test calibration together.

---

## 6. Optimization algorithms and industrial adoption

| Algorithm | Reference | Industrial software support | Fit for our problem |
|---|---|---|---|
| NSGA-II | Deb et al. 2002 [R47] | modeFRONTIER, HEEDS, Isight, optiSLang, pymoo | Default for 2–3 objectives, mixed variables with repair/encoding |
| NSGA-III | Deb & Jain 2014 [R48] | pymoo | 4+ objectives (we expect 4–7) |
| CMA-ES | Hansen & Ostermeier 2001 [R49] | pycma, optiSLang | Continuous, single-objective scalarizations; robust on ill-conditioned landscapes |
| PSO / MOPSO | Kennedy & Eberhart 1995 [K] | many | Baseline; tends to be dominated by CMA-ES/NSGA in benchmarks — to be tested |
| EGO / MOBO (qEHVI, qNEHVI, ParEGO) | Jones et al. [R28]; Daulton et al. 2020/2021 [R50, R51]; BoTorch [R52] | Ax/BoTorch, optiSLang AMOP, HEEDS SHERPA (proprietary hybrid) | Best when HF evaluation is expensive (≲ 200–500 calls) |
| Gradient-based (SQP, adjoint/AD) | Nocedal & Wright [K]; Thoresson et al. [R18] | MATLAB, SciPy | Needs smooth models; lift-off and bump-stop non-smoothness requires smoothing |

Open-source Python stack: **pymoo** [R53], **BoTorch/Ax** [R52], **Optuna** (installed in our environment), **SMT** [R30], **SALib** [R56], **pycma**. In our current environment pymoo/BoTorch/SALib/pycma are **not installed** (sandbox without network) → roadmap risk R-01.

---

## 7. Physics-informed ML, digital twins, calibration and active learning

* **Bayesian calibration of computer models** (Kennedy & O'Hagan 2001) [R54]: $y_{\text{test}}(x) = \eta(x,\theta^*) + \delta(x) + \varepsilon$, with a GP discrepancy $\delta(x)$. This is the canonical framework for our **sim-to-test bias correction**; identifiability between $\theta$ and $\delta$ is a known issue and must be handled with priors from component tests (damper dyno, tyre stiffness rig).
* **Digital twin** in our context = calibrated L2 model + discrepancy model + measured component database per vehicle serial/variant, updated as tests arrive. We adopt this pragmatic definition rather than a real-time-streaming twin (not required for design).
* **Active learning**: GP-variance / expected-improvement / hypervolume-improvement sampling; multi-fidelity cost-aware acquisition. Saltelli/Sobol' global sensitivity [R55–R57] precedes AL to prune variables.
* **DoE**: LHS (McKay et al. 1979) [R58], Sobol' low-discrepancy sequences [K, Sobol' 1967], Morris screening [R59], orthogonal arrays (Taguchi) [K].

---

## 8. Low-speed vehicles vs. passenger cars — modelling differences

| Aspect | Passenger car | Low-speed vehicles (our portfolio) | Modelling consequence |
|---|---|---|---|
| Speed range | 0–200 km/h | Golf cart ≈ ≤ 25 km/h; LSV per FMVSS 500: 20–25 mph max [S6]; sightseeing typically ≤ 30 km/h ⚠ verify GB/T 21268-2014 [S8]; beach buggy ≈ 30–60 km/h ⚠; high-performance single-seat off-road may exceed 30 mph (ROV class, ANSI/ROHVA 1 [S4]) | The "single-seat off-road" platform is **not low-speed**; we model it up to an assumed 70 km/h. |
| Excitation | Stationary random roughness dominates comfort | Discrete obstacles (speed humps, kerbs, tree roots, potholes), turf undulation, sand ripples | Add transient metrics: peak acceleration, VDV (ISO 2631-1), bump-stop contact; ISO 8608 input temporal band $f = n\,v$ shifts low at low $v$. |
| Payload/curb mass | ≈ 0.3–0.4 | Up to ≈ 1.0 for sightseeing ⚠ ASSUMED | Evaluate at curb, half and full load; frequency and attitude spread is a constraint. |
| Suspension topology | Independent (MacPherson, multi-link) | Leaf-spring solid rear axle, trailing arm, simple strut; long-travel double wishbone (off-road) | Topology must be a configuration option; solid axle → coupled roll/vertical. |
| Unsprung/sprung ratio | ≈ 0.10–0.15 | Possibly higher (rear axle with motor/gearbox) ⚠ | Wheel-hop and road-holding matter more. |
| Tyres | Radial, MF data available | Bias-ply turf/ATV tyres, 8–14 in., low pressure 0.3–1.5 bar ⚠ | Low vertical stiffness; MF data must be fitted from tests; soft-soil models. |
| Rollover | SSF ≈ 1.1–1.5 | Narrow-track sightseeing vehicles with high roof/seat → lower SSF | Rollover is a **hard constraint** (static SSF + dynamic LTR). |
| Aerodynamics | Significant | Negligible (except possibly off-road at top speed) | Omit aero downforce; keep simple drag in energy model. |
| Standards | ISO 4138, 7401, 3888 handling tests | ANSI/OPEI Z130.1 (golf cars), ANSI/OPEI Z135 (PTVs), ANSI/ROHVA 1 (ROVs), FMVSS 500 (LSVs), GB/T 21268-2014 (CN sightseeing) [S3–S8] | Constraint values and test procedures must be read from the **purchased** standards (we have not read their full text) → DR-12. |

---

## 9. Commercial software, open-source tools and patents

### 9.1 Design-optimization and AI-engineering software

* **Process integration / design optimization (PIDO)**: ESTECO modeFRONTIER; Siemens HEEDS (SHERPA); Dassault Isight; Ansys optiSLang (MOP – metamodel of optimal prognosis); Altair HyperStudy; MATLAB Global Optimization Toolbox.
* **AI-for-engineering platforms**: Monolith AI, Neural Concept, PhysicsX, Altair physicsAI — product claims are vendor marketing; no independent benchmark on suspension design was found.
* **Open source**: scikit-learn, XGBoost, LightGBM, PyTorch (all installed); pymoo, BoTorch/Ax, GPyTorch, SALib, SMT, emukit, DeepXDE (not installed); Project Chrono.

### 9.2 Patents (preliminary landscape — not an FTO opinion)

| Number | Title (per Google Patents) | Relevance | Status |
|---|---|---|---|
| CN109002577A | 一种悬架的优化方法及系统 (suspension optimization method and system: LHS + sparse response surface + SQP over hard points) | Surrogate-based kinematic optimization | [P] |
| CN104385873A / B | 一种汽车悬架系统的多目标优化方法 (multi-objective optimization of automotive suspension: GA over spring, ARB, damping) | GA-based ride/handling MOO | [P] |
| CN113239458B | 轮胎路噪敏感参数的确定方法及优化方法 (RBF surrogate + optimal LHS for tyre road-noise parameters) | Surrogate + DoE in tyre/chassis | [P] |

Implication: generic "DoE + surrogate + GA/NSGA" claims are crowded prior art. Potentially novel claim space lies in (i) cross-platform transfer of chassis surrogates for **low-speed vehicle families**, (ii) catalogue-constrained mixed discrete MOO with **engineer-gated** active learning against physical tests, (iii) load-range-robust matching for high payload/curb ratios. A professional patent search is required (roadmap §10).

---

## 10. Gap analysis → implications for our system design

| # | Gap identified | Design response | Phase |
|---|---|---|---|
| G1 | Rules of thumb (ride frequency, damping ratio, flat ride) are passenger-car derived | Re-derive from first principles; evaluate their optimality per LSV platform in Phase 7 (pipeline A vs. others) | 2, 3, 7 |
| G2 | No public tyre data for LSV tyres | Parametric tyre model + low-cost test protocol (vertical stiffness vs. pressure, drum or flat-plank cornering test) | 2, 4 |
| G3 | Discrete-obstacle excitation underrepresented | Scenario library: ISO 8608 classes + speed humps + kerb drop + sand ripples | 2, 3 |
| G4 | Payload sensitivity | Robust objectives over load cases (curb / half / full) | 3, 6 |
| G5 | Catalogue-discrete parts | Mixed-variable encoding (part IDs + continuous preload/MR); repair operators | 6 |
| G6 | No controlled multi-platform benchmark of pipelines A–E | Our Phase 7 study with fixed seeds, budgets and statistics | 7 |
| G7 | Sim-to-test discrepancy | Kennedy–O'Hagan-style calibration + component priors; synthetic-truth testbed clearly labelled | 4, 5 |
| G8 | Over-trust in AI predictions | OOD detection, UQ coverage checks, mandatory engineer review gate | 5, 8 |

---

## 11. References

### 11.1 Textbooks and monographs

* **[R1]** Gillespie, T.D. *Fundamentals of Vehicle Dynamics*. SAE International, 1992 (R-114); 2nd ed. 2021. [K]
* **[R2]** Milliken, W.F., Milliken, D.L. *Race Car Vehicle Dynamics*. SAE International, 1995 (R-146). [K]
* **[R3]** Milliken, W.F., Milliken, D.L. *Chassis Design: Principles and Analysis* (based on M. Olley's notes). SAE International, 2002 (R-206). [K]
* **[R4]** Pacejka, H.B. *Tire and Vehicle Dynamics*, 3rd ed. Butterworth-Heinemann, 2012. DOI 10.1016/C2010-0-68548-8. [K]
* **[R5]** Wong, J.Y. *Theory of Ground Vehicles*, 4th ed. Wiley, 2008. ISBN 978-0-470-17038-0. [K]
* **[R6]** Reimpell, J., Stoll, H., Betzler, J.W. *The Automotive Chassis: Engineering Principles*, 2nd ed. Butterworth-Heinemann, 2001. [K]
* **[R7]** Heißing, B., Ersoy, M. (eds.) *Chassis Handbook*. Vieweg+Teubner, 2011. DOI 10.1007/978-3-8348-9789-3. [K]
* **[R8]** Dixon, J.C. *The Shock Absorber Handbook*, 2nd ed. Wiley, 2007. DOI 10.1002/9780470516430. [K]
* **[R9]** Blundell, M., Harty, D. *The Multibody Systems Approach to Vehicle Dynamics*, 2nd ed. Butterworth-Heinemann, 2015. [K]
* **[R10]** Jazar, R.N. *Vehicle Dynamics: Theory and Application*, 3rd ed. Springer, 2017. DOI 10.1007/978-3-319-53441-1. [K]
* **[R11]** Wong, J.Y. *Terramechanics and Off-Road Vehicle Engineering*, 2nd ed. Butterworth-Heinemann, 2010. ISBN 978-0-7506-8561-0. [V]
* **[R13]** Rajamani, R. *Vehicle Dynamics and Control*, 2nd ed. Springer, 2012. DOI 10.1007/978-1-4614-1433-9. [K]
* **[R25]** Myers, R.H., Montgomery, D.C., Anderson-Cook, C.M. *Response Surface Methodology*, 4th ed. Wiley, 2016. [K]
* **[R26]** Forrester, A.I.J., Sóbester, A., Keane, A.J. *Engineering Design via Surrogate Modelling*. Wiley, 2008. DOI 10.1002/9780470770801. [K]
* **[R27]** Rasmussen, C.E., Williams, C.K.I. *Gaussian Processes for Machine Learning*. MIT Press, 2006. http://gaussianprocess.org/gpml/ [K]
* **[R44]** Mastinu, G., Gobbi, M., Miano, C. *Optimal Design of Complex Mechanical Systems: With Applications to Vehicle Engineering*. Springer, 2006. DOI 10.1007/978-3-540-34355-4. [V]

### 11.2 Journal and conference papers

* **[R12]** Rhyne, T.B. "Development of a vertical stiffness relationship for belted radial tires." *Tire Science and Technology* 33(3):136–155, 2005. DOI 10.2346/1.2174340. [V]
* **[R14]** Sharp, R.S., Crolla, D.A. "Road vehicle suspension system design — a review." *Vehicle System Dynamics* 16(3):167–192, 1987. DOI 10.1080/00423118708968877. [V]
* **[R15]** Hrovat, D. "Survey of advanced suspension developments and related optimal control applications." *Automatica* 33(10):1781–1817, 1997. DOI 10.1016/S0005-1098(97)00101-5. [V]
* **[R16]** Gobbi, M., Mastinu, G. "Analytical description and optimization of the dynamic behaviour of passively suspended road vehicles." *J. Sound and Vibration* 245(3):457–481, 2001. DOI 10.1006/jsvi.2001.3591. [V]
* **[R17]** Els, P.S., Theron, N.J., Uys, P.E., Thoresson, M.J. "The ride comfort vs. handling compromise for off-road vehicles." *J. Terramechanics* 44(4):303–317, 2007. DOI 10.1016/j.jterra.2007.05.001. [V]
* **[R18]** Thoresson, M.J., Uys, P.E., Els, P.S., Snyman, J.A. "Efficient optimisation of a vehicle suspension system, using a gradient-based approximation method, Part 1: Mathematical modelling." *Math. Comput. Modelling* 50(9–10):1421–1436, 2009. DOI 10.1016/j.mcm.2009.07.011. [V] (Part 2 in the same issue — DOI to be checked.)
* **[R19]** Pacejka, H.B., Bakker, E. "The Magic Formula tyre model." *Vehicle System Dynamics* 21(sup1):1–18, 1992. DOI 10.1080/00423119208969994. [K]
* **[R20]** Dugoff, H., Fancher, P.S., Segel, L. "An analysis of tire traction properties and their influence on vehicle dynamic performance." SAE Technical Paper 700377, 1970. [K]
* **[R21]** Gipser, M. "FTire – the tire simulation model for all applications related to vehicle dynamics." *Vehicle System Dynamics* 45(sup1):139–151, 2007. DOI 10.1080/00423110801899960. [V]
* **[R22]** Tasora, A., Serban, R., Mazhar, H., et al. "Chrono: An open source multi-physics dynamics engine." In *High Performance Computing in Science and Engineering (HPCSE 2015)*, LNCS 9611, Springer, 2016, pp. 19–49. DOI 10.1007/978-3-319-40361-8_2. [K]
* **[R23]** Serban, R., Taylor, M., Negrut, D., Tasora, A. "Chrono::Vehicle: template-based ground vehicle modelling and simulation." *Int. J. Vehicle Performance* 5(1):18–39, 2019. DOI 10.1504/IJVP.2019.097096. [V]
* **[R24]** Baumal, A.E., McPhee, J.J., Calamai, P.H. "Application of genetic algorithms to the design optimization of an active vehicle suspension system." *Comput. Methods Appl. Mech. Eng.* 163(1–4):87–94, 1998. [V: bibliographic data]; DOI not confirmed — look up before citing.
* **[R28]** Jones, D.R., Schonlau, M., Welch, W.J. "Efficient global optimization of expensive black-box functions." *J. Global Optimization* 13:455–492, 1998. DOI 10.1023/A:1008306431147. [K]
* **[R29]** Forrester, A.I.J., Sóbester, A., Keane, A.J. "Multi-fidelity optimization via surrogate modelling." *Proc. R. Soc. A* 463:3251–3269, 2007. DOI 10.1098/rspa.2007.1900. [K]
* **[R30]** Bouhlel, M.A., Hwang, J.T., Bartoli, N., Lafage, R., Morlier, J., Martins, J.R.R.A. "A Python surrogate modeling framework with derivatives." *Adv. Eng. Software* 135:102662, 2019. DOI 10.1016/j.advengsoft.2019.03.005. [V]
* **[R31]** Breiman, L. "Random forests." *Machine Learning* 45:5–32, 2001. DOI 10.1023/A:1010933404324. [K]
* **[R32]** Chen, T., Guestrin, C. "XGBoost: A scalable tree boosting system." *Proc. KDD*, 2016. DOI 10.1145/2939672.2939785. [K]
* **[R33]** Bekker, M.G. *Theory of Land Locomotion*. University of Michigan Press, 1956. [K]
* **[R34]** Wong, J.Y., Reece, A.R. "Prediction of rigid wheel performance based on the analysis of soil-wheel stresses, Part I." *J. Terramechanics* 4(1):81–98, 1967. DOI 10.1016/0022-4898(67)90105-X. [K]
* **[R35]** Lakshminarayanan, B., Pritzel, A., Blundell, C. "Simple and scalable predictive uncertainty estimation using deep ensembles." *NeurIPS* 2017. arXiv:1612.01474. [K]
* **[R36]** Raissi, M., Perdikaris, P., Karniadakis, G.E. "Physics-informed neural networks…" *J. Comput. Phys.* 378:686–707, 2019. DOI 10.1016/j.jcp.2018.10.045. [K]
* **[R37]** Karniadakis, G.E., et al. "Physics-informed machine learning." *Nature Reviews Physics* 3:422–440, 2021. DOI 10.1038/s42254-021-00314-5. [K]
* **[R38]** Kennedy, M.C., O'Hagan, A. "Predicting the output from a complex computer code when fast approximations are available." *Biometrika* 87(1):1–13, 2000. DOI 10.1093/biomet/87.1.1. [K]
* **[R39]** Perdikaris, P., Raissi, M., Damianou, A., Lawrence, N.D., Karniadakis, G.E. "Nonlinear information fusion algorithms for data-efficient multi-fidelity modelling." *Proc. R. Soc. A* 473:20160751, 2017. DOI 10.1098/rspa.2016.0751. [K]
* **[R40]** Xue, H., Gobbi, M., Matta, A. "Multi-fidelity surrogate-based optimal design of road vehicle suspension systems." *Optimization and Engineering*, 2023. DOI 10.1007/s11081-023-09793-0. [V]
* **[R41]** Lee, S., Kang, N. "Vehicle suspension recommendation system: multi-fidelity neural network-based mechanism design optimization." *Structural and Multidisciplinary Optimization*, 2025 (arXiv 2024). DOI 10.1007/s00158-024-03957-x. [V]
* **[R42]** Lu, L., Jin, P., Pang, G., Zhang, Z., Karniadakis, G.E. "Learning nonlinear operators via DeepONet…" *Nature Machine Intelligence* 3:218–229, 2021. DOI 10.1038/s42256-021-00302-5. [K]
* **[R43]** Li, Z., et al. "Fourier neural operator for parametric partial differential equations." *ICLR* 2021. arXiv:2010.08895. [K]
* **[R45]** "Kinematics design of a MacPherson suspension architecture based on Bayesian optimization." *IEEE Trans. Cybernetics*. DOI 10.1109/TCYB.2021.3122176. [V: title/DOI; authors to be added]
* **[R46]** "Experimental automatic calibration of a semi-active suspension controller via Bayesian optimization." *Control Engineering Practice*, 2021. DOI 10.1016/j.conengprac.2021.104826. [V: title/DOI; authors to be added]
* **[R47]** Deb, K., Pratap, A., Agarwal, S., Meyarivan, T. "A fast and elitist multiobjective genetic algorithm: NSGA-II." *IEEE Trans. Evol. Comput.* 6(2):182–197, 2002. DOI 10.1109/4235.996017. [K]
* **[R48]** Deb, K., Jain, H. "An evolutionary many-objective optimization algorithm using reference-point-based nondominated sorting approach, Part I." *IEEE Trans. Evol. Comput.* 18(4):577–601, 2014. DOI 10.1109/TEVC.2013.2281535. [K]
* **[R49]** Hansen, N., Ostermeier, A. "Completely derandomized self-adaptation in evolution strategies." *Evolutionary Computation* 9(2):159–195, 2001. DOI 10.1162/106365601750190398. [K]
* **[R50]** Daulton, S., Balandat, M., Bakshy, E. "Differentiable expected hypervolume improvement for parallel multi-objective Bayesian optimization." *NeurIPS* 2020. arXiv:2006.05078. [K]
* **[R51]** Daulton, S., Balandat, M., Bakshy, E. "Parallel Bayesian optimization of multiple noisy objectives with expected hypervolume improvement." *NeurIPS* 2021. arXiv:2105.08195. [V]
* **[R52]** Balandat, M., et al. "BoTorch: A framework for efficient Monte-Carlo Bayesian optimization." *NeurIPS* 2020. arXiv:1910.06403. [K]
* **[R53]** Blank, J., Deb, K. "pymoo: Multi-objective optimization in Python." *IEEE Access* 8:89497–89509, 2020. DOI 10.1109/ACCESS.2020.2990567. [K]
* **[R54]** Kennedy, M.C., O'Hagan, A. "Bayesian calibration of computer models." *J. R. Stat. Soc. B* 63(3):425–464, 2001. DOI 10.1111/1467-9868.00294. [K]
* **[R55]** Sobol', I.M. "Global sensitivity indices for nonlinear mathematical models and their Monte Carlo estimates." *Math. Comput. Simulation* 55:271–280, 2001. DOI 10.1016/S0378-4754(00)00270-6. [K]
* **[R56]** Herman, J., Usher, W. "SALib: An open-source Python library for sensitivity analysis." *JOSS* 2(9):97, 2017. DOI 10.21105/joss.00097. [K]
* **[R57]** Saltelli, A. "Making best use of model evaluations to compute sensitivity indices." *Comput. Phys. Commun.* 145:280–297, 2002. DOI 10.1016/S0010-4655(02)00280-1. [K]
* **[R58]** McKay, M.D., Beckman, R.J., Conover, W.J. "A comparison of three methods for selecting values of input variables in the analysis of output from a computer code." *Technometrics* 21(2):239–245, 1979. DOI 10.1080/00401706.1979.10489755. [K]
* **[R59]** Morris, M.D. "Factorial sampling plans for preliminary computational experiments." *Technometrics* 33(2):161–174, 1991. DOI 10.1080/00401706.1991.10484804. [K]
* **[R60]** Chrosniak, J., Ning, J., Behl, M. "Deep Dynamics: Vehicle dynamics modeling with a physics-informed neural network for autonomous racing." arXiv:2312.04374, 2023. [V] (example of PINN + physical-parameter guard in vehicle dynamics)

### 11.3 Standards and regulations (full texts not yet purchased/read — see DR-12)

* **[S1]** ISO 2631-1:1997 Mechanical vibration and shock — Evaluation of human exposure to whole-body vibration — Part 1: General requirements. [K]
* **[S2]** ISO 8608:2016 Mechanical vibration — Road surface profiles — Reporting of measured data. [K]
* **[S3]** ANSI/OPEI Z130.1 Golf cars — Safety and performance specifications. [V: existence/scope]
* **[S4]** ANSI/ROHVA 1 Recreational off-highway vehicles. [V: existence/scope]
* **[S5]** ANSI/OPEI Z135 Personal transportation vehicles — Safety and performance specifications. [V: existence/scope]
* **[S6]** US FMVSS No. 500 Low-speed vehicles, 49 CFR 571.500 (max speed > 20 mph and ≤ 25 mph; GVWR < 3000 lb). [V]
* **[S7]** ISO 4138 (steady-state circular driving), ISO 7401 (lateral transient response), ISO 3888-1/-2 (lane change), ISO 8855 (vehicle axes). [K]
* **[S8]** GB/T 21268-2014 非公路用旅游观光车通用技术条件 (replaces GB/T 21268-2007), current per SAMR listing. [V: status]
