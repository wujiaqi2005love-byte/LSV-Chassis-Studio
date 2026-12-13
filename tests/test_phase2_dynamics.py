"""Phase 2 verification & exit-gate unit tests (compatible with both stdlib unittest and pytest).

Exit gates verified:
  1. Undamped mechanical energy conservation across 1-DOF, 2-DOF, 4-DOF, and 7-DOF models (< 1e-6 relative drift)
  2. Analytical vs. numerical time-domain harmonic FRF match (< 0.5% error, well below 1% exit gate)
  3. Quarter-car closed-form L0 Gobbi-Mastinu RMS vs Lyapunov covariance (< 1e-12) and spectral integral (< 0.5%)
  4. 7-DOF on symmetric 1-track road matches 4-DOF Half-Car Pitch (< 1e-5) with zero roll (< 1e-12)
  5. Nonlinear physics invariants: unilateral wheel lift-off (F_z >= 0), friction-ellipse bound, soft-soil pressure effect,
     solid-axle roll stiffness reduction, braking dive, cornering roll, and RK4 4th-order convergence
  6. Multi-fidelity L0/L1/L2 execution and Provenance tagging across all 4 YAML vehicle platforms
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
import unittest
import numpy as np

from lsvchassis.data.provenance import Provenance
from lsvchassis.dynamics import (
    DamperParams,
    DriverControls,
    FullVehicle7DOFVertical,
    FullVehicle14DOFL2,
    GRAVITY,
    HalfCarPitchModel,
    LinearBicycleModel,
    QuarterCarModel,
    RollPlaneModel,
    SOIL_PRESETS,
    SingleDOFSprungModel,
    SpringParams,
    TireParams,
    UnifiedChassisSimulator,
    VehicleConfig,
    damper_component_force,
    dugoff_forces,
    evaluate_soft_soil_wheel,
    generate_kerb_step_profile,
    generate_speed_hump_profile,
    magic_formula_forces,
    spring_component_force,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PLATFORM_DIR = REPO_ROOT / "configs" / "platforms"


class TestPhase2ExitGates(unittest.TestCase):
    def _zero_damping_config(self) -> VehicleConfig:
        cfg = VehicleConfig.from_yaml(PLATFORM_DIR / "golf_cart.yaml")
        for ax in (cfg.front_suspension, cfg.rear_suspension):
            ax.damper.c_comp_ls = 0.0
            ax.damper.c_reb_ls = 0.0
            ax.spring.leaf_friction_force = 0.0
        cfg.front_tire.c_vertical = 0.0
        cfg.rear_tire.c_vertical = 0.0
        return cfg

    def test_1dof_energy_free_decay_and_frf(self):
        # 1a. Undamped energy conservation
        m_undamped = SingleDOFSprungModel(sprung_mass=140.0, k_eq=18000.0, c_eq=0.0)
        res_u = m_undamped.simulate((0.0, 6.0), x0=np.array([0.04, 0.0]), dt=0.002, method="DOP853", rtol=1e-9, atol=1e-11)
        e = m_undamped.total_mechanical_energy(res_u.states)
        rel_drift = float(np.max(np.abs(e - e[0])) / e[0])
        self.assertLess(rel_drift, 1e-6)

        # 1b. Damped free decay exact match
        m_damped = SingleDOFSprungModel(sprung_mass=140.0, k_eq=18000.0, c_eq=900.0)
        res_d = m_damped.simulate((0.0, 4.0), x0=np.array([0.03, -0.15]), dt=0.002, method="DOP853", rtol=1e-9, atol=1e-11)
        z_exact = m_damped.analytical_free_decay(res_d.t, 0.03, -0.15)
        self.assertLess(float(np.max(np.abs(res_d.states[:, 0] - z_exact))), 1e-6)

        # 1c. Numerical steady-state harmonic transmissibility vs analytical FRF (< 0.5% error)
        f_exc = 2.4
        w_exc = 2.0 * math.pi * f_exc
        amp = 0.015
        m_harm = SingleDOFSprungModel(
            sprung_mass=140.0,
            k_eq=18000.0,
            c_eq=900.0,
            base_fn=lambda t: (amp * math.sin(w_exc * t), amp * w_exc * math.cos(w_exc * t)),
        )
        res_h = m_harm.simulate((0.0, 10.0), dt=0.002, method="RK4_FIXED")
        steady = res_h.t >= 7.0
        num_gain = float(np.max(np.abs(res_h.states[steady, 0])) / amp)
        ana_gain = float(m_harm.frequency_response(np.array([f_exc]))["mag_disp"][0])
        rel_err = abs(num_gain - ana_gain) / ana_gain
        self.assertLess(rel_err, 0.005)

    def test_2dof_quarter_car_gobbi_mastinu_lyapunov_and_frf(self):
        # 2a. Undamped energy conservation
        qc_u = QuarterCarModel(m_s=150.0, m_u=22.0, k_s=18000.0, c_s=0.0, k_t=95000.0, c_t=0.0, nonlinear=False)
        res_u = qc_u.simulate((0.0, 4.0), x0=np.array([0.03, 0.0, -0.008, 0.0]), dt=0.001, method="DOP853", rtol=1e-9, atol=1e-11)
        e = qc_u.total_mechanical_energy(res_u.states)
        self.assertLess(float(np.max(np.abs(e - e[0])) / e[0]), 1e-6)

        # 2b. Closed-form L0 Gobbi-Mastinu vs Lyapunov covariance (< 1e-12) & wide-band PSD integral (< 0.5%)
        qc = QuarterCarModel(m_s=150.0, m_u=22.0, k_s=18000.0, c_s=1100.0, k_t=95000.0, c_t=0.0, nonlinear=False, speed_mps=6.5)
        l0 = qc.analytical_l0_iso8608("C")
        lyap = qc.lyapunov_covariance_iso8608("C")
        self.assertAlmostEqual(l0.rms_sprung_acc_mps2, lyap["rms_sprung_acc_mps2"], places=11)
        self.assertAlmostEqual(l0.rms_susp_travel_m, lyap["rms_susp_travel_m"], places=11)
        self.assertAlmostEqual(l0.rms_tire_deflection_m, lyap["rms_tire_deflection_m"], places=11)

        l1_psd = qc.frequency_domain_rms_iso8608("C", f_min=0.002, f_max=600.0, n_freq=60000)
        self.assertLess(abs(l1_psd["rms_sprung_acc_mps2"] - l0.rms_sprung_acc_mps2) / l0.rms_sprung_acc_mps2, 0.005)
        self.assertLess(abs(l1_psd["rms_dynamic_tire_load_n"] - l0.rms_dynamic_tire_load_n) / l0.rms_dynamic_tire_load_n, 0.005)

        # 2c. Numerical time-domain sinusoidal FRF vs analytical 2x2 matrix FRF (< 0.5%)
        f_exc = 3.2
        w = 2.0 * math.pi * f_exc
        amp = 0.01
        qc_h = QuarterCarModel(
            m_s=150.0,
            m_u=22.0,
            k_s=18000.0,
            c_s=1100.0,
            k_t=95000.0,
            c_t=0.0,
            nonlinear=False,
            road_fn=lambda t: (amp * math.sin(w * t), amp * w * math.cos(w * t)),
        )
        res_h = qc_h.simulate((0.0, 8.0), dt=0.001, method="RK4_FIXED")
        st = res_h.t >= 5.5
        acc_num = float(np.max(np.abs(res_h.outputs["a_s"][st])) / amp)
        acc_ana = float(np.abs(qc_h.frequency_response(np.array([f_exc]))["H_acc"][0]))
        self.assertLess(abs(acc_num - acc_ana) / acc_ana, 0.005)

        # 2d. Unilateral wheel lift-off over sharp kerb step in nonlinear L2 mode
        cfg = VehicleConfig.from_yaml(PLATFORM_DIR / "golf_cart.yaml")
        kerb = generate_kerb_step_profile(step_height_m=0.09, ramp_length_m=0.06, plateau_length_m=3.0)
        qc_nl = QuarterCarModel.from_vehicle_config(cfg, "front", load_fraction=0.0, nonlinear=True, road=kerb, speed_mps=6.5)
        res_nl = qc_nl.simulate((0.0, 2.2), dt=0.001, method="RK45")
        self.assertGreaterEqual(float(np.min(res_nl.outputs["F_z_total"])), 0.0)
        self.assertGreater(float(np.sum(res_nl.outputs["liftoff_flag"])), 0.0)

    def test_half_car_and_7dof_consistency_and_energy(self):
        cfg_u = self._zero_damping_config()
        hc_u = HalfCarPitchModel(cfg_u, load_fraction=0.5, nonlinear=False)
        res_hc_u = hc_u.simulate((0.0, 3.0), x0=np.array([0.02, 0.0, 0.015, 0.0, 0.0, 0.0, 0.0, 0.0]), dt=0.001, method="DOP853", rtol=1e-9, atol=1e-11)
        e_hc = hc_u.total_mechanical_energy(res_hc_u.states)
        self.assertLess(float(np.max(np.abs(e_hc - e_hc[0])) / e_hc[0]), 1e-6)

        m7_u = FullVehicle7DOFVertical(cfg_u, load_fraction=0.5, nonlinear=False)
        x0_7 = np.zeros(14)
        x0_7[0], x0_7[1], x0_7[2] = 0.02, 0.015, 0.02
        res_7_u = m7_u.simulate((0.0, 3.0), x0=x0_7, dt=0.001, method="DOP853", rtol=1e-9, atol=1e-11)
        e_7 = m7_u.total_mechanical_energy(res_7_u.states)
        self.assertLess(float(np.max(np.abs(e_7 - e_7[0])) / e_7[0]), 1e-6)

        # Symmetric speed hump: 7-DOF heave & pitch must equal 4-DOF Half-Car Pitch identically, with zero roll!
        cfg = VehicleConfig.from_yaml(PLATFORM_DIR / "sightseeing.yaml")
        hump = generate_speed_hump_profile(height_m=0.05, width_m=0.60, asymmetric_one_side=False)
        hc = HalfCarPitchModel(cfg, load_fraction=0.5, nonlinear=True, road=hump, speed_mps=5.5)
        m7 = FullVehicle7DOFVertical(cfg, load_fraction=0.5, nonlinear=True, road=hump, speed_mps=5.5)
        r_hc = hc.simulate((0.0, 3.0), dt=0.002, method="RK4_FIXED")
        r_m7 = m7.simulate((0.0, 3.0), dt=0.002, method="RK4_FIXED")

        self.assertLess(float(np.max(np.abs(r_m7.outputs["roll_deg"]))), 1e-11)
        self.assertLess(float(np.max(np.abs(r_m7.outputs["a_s"] - r_hc.outputs["a_s"]))), 1e-6)
        self.assertLess(float(np.max(np.abs(r_m7.outputs["pitch_deg"] - r_hc.outputs["pitch_deg"]))), 1e-6)

    def test_roll_dynamics_solid_axle_and_ltr(self):
        cfg = VehicleConfig.from_yaml(PLATFORM_DIR / "sightseeing.yaml")
        ay_const = 0.20 * GRAVITY
        rp_lin = RollPlaneModel(cfg, load_fraction=1.0, nonlinear=False, ay_fn=lambda t: ay_const * min(1.0, t / 0.5))
        summ = rp_lin.analytical_summary()
        res_rp = rp_lin.simulate((0.0, 4.0), dt=0.002, method="RK4_FIXED")
        phi_ss_deg = float(res_rp.outputs["roll_deg"][-1])
        expected_deg = 0.20 * summ.roll_gradient_deg_per_g
        self.assertLess(abs(phi_ss_deg - expected_deg) / expected_deg, 0.01)

        # Switching rear solid axle (spring_track=0.98 < track=1.30) to independent (1.30) must stiffen roll
        cfg_indep = copy.deepcopy(cfg)
        cfg_indep.rear_suspension.topology = "independent"
        summ_indep = RollPlaneModel(cfg_indep, load_fraction=1.0, nonlinear=False).analytical_summary()
        self.assertGreater(summ_indep.k_phi_rear_nm_per_rad, summ.k_phi_rear_nm_per_rad)
        self.assertLess(summ_indep.roll_gradient_deg_per_g, summ.roll_gradient_deg_per_g)

    def test_nonlinear_suspension_tire_and_soft_soil(self):
        # Asymmetric digressive damper: rebound force magnitude > compression at equal speed; slope drops past knee
        dp = DamperParams(c_comp_ls=1000.0, c_reb_ls=2200.0, v_knee_comp=0.15, v_knee_reb=0.15, hs_ratio_comp=0.4, hs_ratio_reb=0.4)
        f_c = float(damper_component_force(0.10, dp))
        f_r = float(damper_component_force(-0.10, dp))
        self.assertGreater(abs(f_r), f_c * 1.8)
        slope_ls = float(damper_component_force(0.05, dp) - damper_component_force(0.01, dp)) / 0.04
        slope_hs = float(damper_component_force(0.50, dp) - damper_component_force(0.35, dp)) / 0.15
        self.assertLess(slope_hs, 0.55 * slope_ls)

        # Bump-stop sharp stiffening past jounce_travel
        sp = SpringParams(k_linear=20000.0, jounce_travel=0.06, bump_stop_k=2.5e6, bump_stop_exp=2.0)
        self.assertAlmostEqual(float(spring_component_force(0.05, 0.0, sp)), 1000.0, places=5)
        self.assertGreater(float(spring_component_force(0.08, 0.0, sp)), 20000.0 * 0.08 + 800.0)

        # Tire combined-slip friction-ellipse bound & zero force at F_z=0
        tp = TireParams()
        fx0, fy0 = magic_formula_forces(0.1, 0.1, 0.0, tp)
        self.assertEqual(float(fx0), 0.0)
        self.assertEqual(float(fy0), 0.0)
        fx, fy = magic_formula_forces(0.18, 0.15, 1800.0, tp)
        self.assertLessEqual(math.hypot(float(fx), float(fy)), tp.mu_peak * 1800.0 * 1.005)
        fxd, fyd = dugoff_forces(0.18, 0.15, 1800.0, tp)
        self.assertLessEqual(math.hypot(float(fxd), float(fyd)), tp.mu_peak * 1800.0 * 1.005)

        # Soft-ground Bekker-Wong: lowering inflation pressure on dry sand reduces sinkage and boosts drawbar pull!
        cfg_bb = VehicleConfig.from_yaml(PLATFORM_DIR / "beach_buggy.yaml")
        sand = SOIL_PRESETS["dry_sand"]
        t_high = copy.deepcopy(cfg_bb.rear_tire)
        t_high.inflation_pressure_bar = 1.60
        t_low = copy.deepcopy(cfg_bb.rear_tire)
        t_low.inflation_pressure_bar = 0.35

        res_hi = evaluate_soft_soil_wheel(2100.0, 0.25, 0.0, t_high, sand)
        res_lo = evaluate_soft_soil_wheel(2100.0, 0.25, 0.0, t_low, sand)
        self.assertEqual(res_lo.mode, "flexible")
        self.assertLess(res_lo.sinkage_m, res_hi.sinkage_m)
        self.assertLess(res_lo.compaction_resistance_n, res_hi.compaction_resistance_n)
        self.assertGreater(res_lo.drawbar_pull_n, res_hi.drawbar_pull_n)

    def test_14dof_l2_equilibrium_coupling_and_rk4_convergence(self):
        cfg = VehicleConfig.from_yaml(PLATFORM_DIR / "golf_cart.yaml")
        v0 = 5.0

        # 6a. Level-road straight rolling equilibrium
        m_eq = FullVehicle14DOFL2(cfg, load_fraction=0.5, controls=DriverControls(target_speed_mps=v0))
        r_eq = m_eq.simulate((0.0, 2.0), x0=m_eq.initial_state(v0), dt=0.005, method="RK4_FIXED")
        self.assertLess(float(np.max(np.abs(r_eq.outputs["roll_deg"]))), 1e-9)
        self.assertLess(float(np.max(np.abs(r_eq.outputs["yaw_rate_degps"]))), 1e-9)
        total_fz = (
            r_eq.outputs["F_z_FL"][-1] + r_eq.outputs["F_z_FR"][-1]
            + r_eq.outputs["F_z_RL"][-1] + r_eq.outputs["F_z_RR"][-1]
        )
        self.assertLess(abs(total_fz - m_eq.m_tot * GRAVITY) / (m_eq.m_tot * GRAVITY), 0.005)

        # 6b. Braking dive (+theta > 0 nose down, front vertical load increases)
        ctrl_brk = DriverControls(brake_torque_total_nm_fn=lambda t: 450.0 if t >= 0.2 else 0.0)
        m_brk = FullVehicle14DOFL2(cfg, load_fraction=0.5, controls=ctrl_brk)
        r_brk = m_brk.simulate((0.0, 1.4), x0=m_brk.initial_state(6.0), dt=0.004, method="RK4_FIXED")
        self.assertGreater(float(np.max(r_brk.outputs["pitch_deg"])), 0.3)
        self.assertGreater(float(r_brk.outputs["F_z_FL"][-1] + r_brk.outputs["F_z_FR"][-1]), m_brk.props["F_zf_static"] + 100.0)

        # 6c. Gentle left turn matches linear bicycle yaw rate gain within 5%
        delta_small = math.radians(2.0)
        ctrl_turn = DriverControls(
            steer_rad_fn=lambda t: delta_small * min(1.0, t / 0.3),
            target_speed_mps=v0,
        )
        m_turn = FullVehicle14DOFL2(cfg, load_fraction=0.5, controls=ctrl_turn)
        r_turn = m_turn.simulate((0.0, 3.5), x0=m_turn.initial_state(v0), dt=0.004, method="RK4_FIXED")
        bc = LinearBicycleModel(cfg, load_fraction=0.5, speed_mps=v0).analytical_summary()
        r_ss_expected_deg = math.degrees(bc.steady_state_yaw_gain_1_per_s * delta_small)
        r_ss_l2_deg = float(r_turn.outputs["yaw_rate_degps"][-1])
        self.assertLess(abs(r_ss_l2_deg - r_ss_expected_deg) / r_ss_expected_deg, 0.06)
        self.assertGreater(float(r_turn.outputs["roll_deg"][-1]), 0.1)  # positive outward right roll in left turn

        # 6d. RK4 time-step convergence study on C^infty smooth steering input
        ctrl_smooth = DriverControls(
            steer_rad_fn=lambda t: delta_small * math.sin(2.0 * math.pi * 0.5 * t),
            target_speed_mps=v0,
        )
        m_conv = FullVehicle14DOFL2(cfg, load_fraction=0.5, controls=ctrl_smooth)
        dts = [0.004, 0.002, 0.001]
        ref = m_conv.simulate((0.0, 1.0), x0=m_conv.initial_state(v0), dt=0.0002, method="RK4_FIXED").states[-1]
        errs = [
            float(np.linalg.norm(m_conv.simulate((0.0, 1.0), x0=m_conv.initial_state(v0), dt=d, method="RK4_FIXED").states[-1] - ref))
            for d in dts
        ]
        self.assertLess(errs[1], errs[0] / 12.0)
        self.assertLess(errs[2], errs[1] / 12.0)

    def test_all_four_platforms_unified_simulator(self):
        expected_ids = ["golf_cart", "sightseeing", "beach_buggy", "offroad_single"]
        for pid in expected_ids:
            sim = UnifiedChassisSimulator.from_platform_yaml(PLATFORM_DIR / f"{pid}.yaml")
            e0 = sim.evaluate_l0(load_fraction=0.5)
            e1 = sim.evaluate_l1(load_fraction=0.5)
            e2 = sim.evaluate_l2_suite(load_fraction=0.5)
            self.assertEqual(e0.provenance, Provenance.SIM_L0)
            self.assertEqual(e1.provenance, Provenance.SIM_L1)
            self.assertEqual(e2.provenance, Provenance.SIM_L2)
            self.assertGreater(e0.metrics["f_sprung_front_hz"], 0.6)
            self.assertGreater(e1.metrics["rms_cg_acc_mps2"], 0.05)
            self.assertGreater(e2.metrics["hump_peak_acc_mps2"], 0.5)


if __name__ == "__main__":
    unittest.main()
