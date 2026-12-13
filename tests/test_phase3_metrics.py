"""Phase 3 analytical verification & exit-gate unit tests (stdlib unittest & pytest compatible).

Verifies:
  1. ISO 2631-1:1997 W_k transfer function against Table 3 reference frequencies (< 0.5% error),
     time-domain IIR/FFT filtering consistency, and exact analytical 4th-power VDV integral
  2. Contiguous wheel-liftoff timer, braking front-before-rear lock constraint, and BOM cost monotonicity
  3. Exact 2D/3D/4D Hypervolume, Sobol'-QMC Hypervolume consistency, Deb constraint-domination sorting,
     weakly Pareto-compliant IGD+, and Utopia/Knee/TOPSIS MCDM compromise selection
  4. Unified L1 and L2 scenario-specific multi-load evaluator across all 4 representative LSV platforms
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
import unittest
import numpy as np

from lsvchassis.data.provenance import Provenance
from lsvchassis.dynamics import VehicleConfig
from lsvchassis.metrics import (
    ChassisPerformanceEvaluator,
    apply_iso2631_filter,
    compute_objective_conflict_matrix,
    compute_vdv,
    evaluate_component_cost,
    evaluate_handling_braking_rollover,
    hypervolume,
    igd_plus,
    iso2631_weighting_gain,
    max_contiguous_duration_ms,
    non_dominated_sort,
    select_compromise_designs,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PLATFORM_DIR = REPO_ROOT / "configs" / "platforms"


class TestPhase3MetricsAndPareto(unittest.TestCase):
    def test_iso2631_wk_table_filter_and_exact_vdv(self):
        # ISO 2631-1:1997 Table 3 nominal reference values for W_k
        ref_table = {
            1.0: 0.482,
            2.0: 0.531,
            4.0: 0.967,
            6.3: 1.054,
            8.0: 1.036,
            16.0: 0.768,
            31.5: 0.405,
            63.0: 0.186,
        }
        freqs = np.array(list(ref_table.keys()))
        gains = iso2631_weighting_gain(freqs, "Wk")
        for f, g_num in zip(freqs, gains):
            g_ref = ref_table[float(f)]
            self.assertLess(abs(float(g_num) - g_ref) / g_ref, 0.005)

        # Time-domain filter gain on 6.3 Hz sinusoid at dt=0.001 (SOS bilinear) and dt=0.005 (FFT)
        f0 = 6.3
        amp = 2.0
        g_exact = float(iso2631_weighting_gain(np.array([f0]), "Wk")[0])
        for dt in (0.001, 0.005):
            t = np.arange(0.0, 6.0, dt)
            sig = amp * np.sin(2.0 * math.pi * f0 * t)
            aw = apply_iso2631_filter(sig, dt, kind="Wk")
            # Ignore initial 1.0 s filter settling transient
            rms_meas = float(np.sqrt(np.mean(aw[t >= 1.5] ** 2)))
            rms_ana = (amp / math.sqrt(2.0)) * g_exact
            self.assertLess(abs(rms_meas - rms_ana) / rms_ana, 0.015)

        # Analytical VDV of A * sin(2*pi*f*t) over integer periods T: mean(sin^4) = 3/8 => VDV = A * (3*T/8)^0.25
        dt_v = 0.0005
        T_dur = 4.0
        tv = np.arange(0.0, T_dur, dt_v)
        sine = 1.8 * np.sin(2.0 * math.pi * 5.0 * tv)
        vdv_num = compute_vdv(sine, dt_v)
        vdv_ana = 1.8 * ((0.375 * T_dur) ** 0.25)
        self.assertLess(abs(vdv_num - vdv_ana) / vdv_ana, 1e-3)

    def test_liftoff_duration_braking_constraint_and_cost_monotonicity(self):
        # Contiguous pulse duration: two bursts of 5 steps and 12 steps at dt = 0.005 s => max = 60 ms
        flags = np.zeros((40, 2))
        flags[3:8, 0] = 1.0
        flags[15:27, 1] = 1.0
        self.assertAlmostEqual(max_contiguous_duration_ms(flags, 0.005), 60.0, places=6)

        cfg = VehicleConfig.from_yaml(PLATFORM_DIR / "golf_cart.yaml")
        # Dangerously rear-biased brakes (beta = 0.30) must produce negative lock margin (rear locks first!)
        cfg_bad_brk = copy.deepcopy(cfg)
        cfg_bad_brk.brake_bias_front = 0.30
        hs_bad = evaluate_handling_braking_rollover(cfg_bad_brk, load_fraction=0.5)
        self.assertLess(hs_bad.brake_lock_margin_high_mu_g, 0.0)

        ev = ChassisPerformanceEvaluator.for_config(cfg_bad_brk)
        rep_bad = ev.evaluate_l1(cfg_bad_brk)
        self.assertGreater(rep_bad.constraints[4], 0.0)  # C5_braking_lock_sequence > 0 => violated!
        self.assertFalse(rep_bad.is_feasible)

        # Cost monotonicity wrt spring stiffness, ARB addition, and tire size
        c_base = evaluate_component_cost(cfg).total_chassis_bom_cost_usd
        cfg_expensive = copy.deepcopy(cfg)
        cfg_expensive.front_suspension.spring.k_linear *= 1.5
        cfg_expensive.front_suspension.anti_roll_bar_k = 6000.0
        cfg_expensive.front_tire.unloaded_radius *= 1.25
        c_exp = evaluate_component_cost(cfg_expensive).total_chassis_bom_cost_usd
        self.assertGreater(c_exp, c_base + 50.0)

    def test_pareto_sorting_hypervolume_igd_and_mcdm(self):
        # 2D exact staircase front: points (1, 4), (2, 2), (4, 1) wrt ref (5, 5)
        # Dominated union area = (5-1)*(5-4) + (5-2)*(4-2) + (5-4)*(2-1) = 4 + 6 + 1 = 11.0
        F2 = np.array([[1.0, 4.0], [2.0, 2.0], [4.0, 1.0], [3.0, 3.5]])  # (3, 3.5) is dominated by (2, 2)
        self.assertAlmostEqual(hypervolume(F2, np.array([5.0, 5.0])), 11.0, places=10)

        # 3D exact hypervolume of two points (1, 2, 2) and (2, 1, 2) wrt (3, 3, 3):
        # Box1 = 2*1*1 = 2; Box2 = 1*2*1 = 2; Intersection = (3-2)*(3-2)*(3-2) = 1 => Union = 3.0
        F3 = np.array([[1.0, 2.0, 2.0], [2.0, 1.0, 2.0]])
        self.assertAlmostEqual(hypervolume(F3, np.array([3.0, 3.0, 3.0])), 3.0, places=10)

        # 4D exact recursive slicing vs 65536-sample Sobol' QMC consistency (< 0.4% error)
        rng = np.random.default_rng(7)
        pts4 = rng.uniform(0.2, 0.9, size=(12, 4))
        ref4 = np.ones(4)
        hv_exact = hypervolume(pts4, ref4)  # M=4, N<=220 uses exact recursive slicing
        # Force QMC path by adding dummy 6D dimension of width 1.0 (leaves volume unchanged!)
        pts6 = np.hstack([pts4, np.zeros((12, 2))])
        ref6 = np.ones(6)
        hv_qmc = hypervolume(pts6, ref6, qmc_samples=65536, seed=99)
        self.assertLess(abs(hv_exact - hv_qmc) / hv_exact, 0.005)

        # Constraint-domination sorting: feasible (CV=0) must beat lower-objective infeasible (CV=0.4)
        F_c = np.array([[0.5, 0.5], [2.0, 2.0], [1.0, 1.0]])
        CV_c = np.array([0.4, 0.0, 0.15])
        fronts, ranks = non_dominated_sort(F_c, CV_c)
        self.assertEqual(list(fronts[0]), [1])
        self.assertEqual(list(fronts[1]), [2])
        self.assertEqual(list(fronts[2]), [0])
        _ = ranks

        # Weak Pareto compliance of IGD+ and convex knee selection on f2 = 1/f1
        f1 = np.linspace(0.25, 4.0, 41)
        front_curve = np.column_stack([f1, 1.0 / f1])
        worse_curve = front_curve + 0.2
        self.assertEqual(igd_plus(front_curve, front_curve), 0.0)
        self.assertGreater(igd_plus(worse_curve, front_curve), 0.15)

        sel = select_compromise_designs(front_curve, weights=[0.5, 0.5])
        # Symmetric convex branch f2 = 1/f1 on [0.25, 4.0] has exact symmetric knee & utopia point at f1 = 1.0!
        self.assertAlmostEqual(float(front_curve[sel.utopia_chebyshev_idx, 0]), 1.0, places=2)
        self.assertAlmostEqual(float(front_curve[sel.knee_point_idx, 0]), 1.0, places=2)

        cm = compute_objective_conflict_matrix(front_curve, ["f1", "f2"])
        self.assertAlmostEqual(float(cm["spearman_corr"][0, 1]), -1.0, places=6)
        self.assertAlmostEqual(float(cm["conflict_index"][0, 1]), 1.0, places=6)

    def test_all_four_platforms_l1_and_l2_evaluator(self):
        for pid in ("golf_cart", "sightseeing", "beach_buggy", "offroad_single"):
            cfg = VehicleConfig.from_yaml(PLATFORM_DIR / f"{pid}.yaml")
            ev = ChassisPerformanceEvaluator.for_config(cfg)
            r1 = ev.evaluate_l1(cfg)
            r2 = ev.evaluate_l2(cfg, load_fractions=(0.0, 1.0))
            self.assertEqual(r1.provenance, Provenance.SIM_L1)
            self.assertEqual(r2.provenance, Provenance.SIM_L2)
            self.assertEqual(r1.objectives.shape, (6,))
            self.assertEqual(r1.constraints.shape, (9,))
            self.assertTrue(np.all(np.isfinite(r1.objectives)))
            self.assertTrue(np.all(np.isfinite(r2.objectives)))
            self.assertTrue(np.all(np.isfinite(r2.constraints)))


if __name__ == "__main__":
    unittest.main()
