"""Unified multi-load, scenario-aware chassis performance and constraint evaluator.

Maps any `VehicleConfig` -> `ChassisEvaluationReport` at either:
  - fidelity = 'L1' (~25-35 ms across 3 load cases: exact 7-DOF spectral ISO 2631-1 W_k/W_e integration
    + analytical impact/rollover/handling/braking/traversability/energy/cost)
  - fidelity = 'L2' (~3-5 s across load cases: full nonlinear 7-DOF random road + discrete obstacle
    + coupled 14-DOF nonlinear J-turn)

Canonical 6 minimization objectives F(x) = [J_1, J_2, J_3, J_4, J_5, J_6]:
  J_1 : Load-averaged ISO 2631-1 W_k weighted worst-seat vertical RMS acceleration [m/s^2]
  J_2 : Attitude & obstacle shock composite: 0.5 * peak_seat_acc_obstacle [m/s^2] + 0.35 * roll_grad [deg/g] + 1.5 * rms_pitch [deg]
  J_3 : Load-averaged max-corner dynamic tire load coefficient sigma_{F_z} / F_{z,static} [-]
  J_4 : Handling agility & stability penalty: understeer band deviation [deg/g] + 1.2 * yaw_rise_time_90 [s] + 0.02 * yaw_overshoot [%]
  J_5 : Mobility & energy composite: specific energy [Wh/km] - 80.0 * soft_soil_DP_to_W (for off-road/sand platforms)
  J_6 : Parametric chassis BOM cost [USD]

Hard safety constraints g_j(x) <= 0 (normalized by threshold scales so all g_j are dimensionless O(1),
evaluated strictly in WORST CASE across all load fractions):
  g_1 : Bump-stop penetration / jounce travel envelope violation
  g_2 : Wheel lift-off fraction & contiguous airborne duration violation
  g_3 : Static Stability Factor (SSF) violation
  g_4 : Dynamic rollover Load Transfer Ratio (|LTR|) violation
  g_5 : Braking front-before-rear lock stability violation (worst over mu=0.30 and mu=0.80)
  g_6 : Laden ground clearance & soft-soil belly-drag clearance violation
  g_7 : Motion-ratio packaging envelope violation
  g_8 : Dynamic tire load / tire overload violation
  g_9 : Sprung ride natural frequency band violation across curb and full GVW
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Tuple
import math
import numpy as np
from scipy.special import ndtr

from lsvchassis.data.provenance import Provenance
from lsvchassis.dynamics.base import CORNERS, GRAVITY
from lsvchassis.dynamics.full_vehicle_l2 import DriverControls, FullVehicle14DOFL2
from lsvchassis.dynamics.full_vertical_7dof import FullVehicle7DOFVertical
from lsvchassis.dynamics.parameters import VehicleConfig
from lsvchassis.dynamics.quarter_car import QuarterCarModel
from lsvchassis.dynamics.road import (
    generate_iso8608_profile,
    generate_speed_hump_profile,
    iso8608_psd_temporal,
)
from lsvchassis.dynamics.suspension import damper_component_force
from lsvchassis.metrics.mobility_energy_cost import (
    ComponentCostMetrics,
    EnergyConsumptionMetrics,
    TraversabilityMetrics,
    evaluate_component_cost,
    evaluate_energy_consumption,
    evaluate_traversability,
)
from lsvchassis.metrics.road_holding_and_safety import (
    SteeringBrakingRolloverMetrics,
    TravelAndRoadHoldingMetrics,
    evaluate_handling_braking_rollover,
    evaluate_travel_and_road_holding,
)
from lsvchassis.metrics.scenarios import SCENARIO_PROFILES, ScenarioProfile
from lsvchassis.metrics.vibration import (
    ImpactMetrics,
    VibrationComfortMetrics,
    evaluate_obstacle_impact,
    evaluate_random_road_vibration,
    iso2631_weighting_gain,
)

OBJECTIVE_NAMES: Tuple[str, ...] = (
    "J1_ride_wk_seat_mps2",
    "J2_attitude_impact_score",
    "J3_dynamic_tire_load_coeff",
    "J4_handling_penalty",
    "J5_energy_mobility_score",
    "J6_chassis_bom_cost_usd",
)

CONSTRAINT_NAMES: Tuple[str, ...] = (
    "C1_suspension_travel_envelope",
    "C2_wheel_liftoff_limit",
    "C3_static_stability_ssf",
    "C4_dynamic_rollover_ltr",
    "C5_braking_lock_sequence",
    "C6_ground_clearance_min",
    "C7_packaging_motion_ratio",
    "C8_tire_dynamic_load_limit",
    "C9_ride_frequency_band",
)


@dataclass
class PerLoadMetrics:
    load_fraction: float
    f_sprung_front_hz: float
    f_sprung_rear_hz: float
    vibration: VibrationComfortMetrics
    impact: ImpactMetrics
    travel_grip: TravelAndRoadHoldingMetrics
    handling_safety: SteeringBrakingRolloverMetrics
    traversability: TraversabilityMetrics
    energy: EnergyConsumptionMetrics


@dataclass
class ChassisEvaluationReport:
    platform_id: str
    fidelity: str
    provenance: Provenance
    objectives: np.ndarray                      # shape (6,)
    objective_names: Tuple[str, ...]
    constraints: np.ndarray                     # shape (9,), feasible iff all <= 0
    constraint_names: Tuple[str, ...]
    total_constraint_violation: float           # sum(max(0, g_j))
    is_feasible: bool
    cost: ComponentCostMetrics
    per_load: Dict[float, PerLoadMetrics] = field(default_factory=dict)
    summary_metrics: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


class ChassisPerformanceEvaluator:
    """Scenario-aware evaluator computing all 13 metric categories, 6 objectives, and 9 hard constraints."""

    def __init__(self, profile: ScenarioProfile | None = None, platform_id: str = "golf_cart") -> None:
        if profile is not None:
            self.profile = profile
        else:
            self.profile = SCENARIO_PROFILES[platform_id]

    @classmethod
    def for_config(cls, cfg: VehicleConfig) -> "ChassisPerformanceEvaluator":
        pid = cfg.platform_id if cfg.platform_id in SCENARIO_PROFILES else "golf_cart"
        return cls(SCENARIO_PROFILES[pid])

    def _evaluate_single_load_l1(self, cfg: VehicleConfig, lf: float) -> PerLoadMetrics:
        prof = self.profile
        v_cruise = max(1.0, prof.cruise_speed_fraction * cfg.max_speed_kmh / 3.6)

        qc_f = QuarterCarModel.from_vehicle_config(cfg, "front", lf, nonlinear=False, speed_mps=v_cruise)
        qc_r = QuarterCarModel.from_vehicle_config(cfg, "rear", lf, nonlinear=False, speed_mps=v_cruise)
        sf = qc_f.analytical_l0_iso8608(prof.road_class, speed_mps=v_cruise)
        sr = qc_r.analytical_l0_iso8608(prof.road_class, speed_mps=v_cruise)

        # Exact 7-DOF spectral matrix integration with ISO 2631-1 |W_k(f)|^2 and |W_e(f)|^2 at CG & worst seat
        m7 = FullVehicle7DOFVertical(cfg, load_fraction=lf, nonlinear=False, speed_mps=v_cruise)
        freqs = np.linspace(0.10, 50.0, 600)
        w = 2.0 * np.pi * freqs
        gz = iso8608_psd_temporal(freqs, v_cruise, road_class=prof.road_class)
        wk_gain2 = iso2631_weighting_gain(freqs, "Wk") ** 2
        we_gain2 = iso2631_weighting_gain(freqs, "We") ** 2
        H = m7.frequency_response_matrix(freqs)

        n_spat = freqs / v_cruise
        t_mean = 0.5 * (cfg.track_front + cfg.track_rear)
        coh = np.exp(-0.8 * np.pi * n_spat * t_mean)
        delay = np.exp(-1j * w * (cfg.wheelbase / v_cruise))

        sx, sy = prof.worst_seat_x_from_cg_m, prof.worst_seat_y_from_cg_m
        c_seat = np.array([1.0, -sx, sy, 0.0, 0.0, 0.0, 0.0], dtype=float)

        psd_acg = np.zeros_like(freqs)
        psd_aseat = np.zeros_like(freqs)
        psd_pitch = np.zeros_like(freqs)
        psd_roll = np.zeros_like(freqs)
        psd_pacc = np.zeros_like(freqs)
        psd_racc = np.zeros_like(freqs)
        psd_j = np.zeros((len(freqs), 4))
        psd_jv = np.zeros((len(freqs), 4))
        psd_fz = np.zeros((len(freqs), 4))

        for k in range(len(freqs)):
            c_lr = coh[k]
            d = delay[k]
            dc = np.conj(d)
            S_r = np.array(
                [
                    [1.0, c_lr, dc, c_lr * dc],
                    [c_lr, 1.0, c_lr * dc, dc],
                    [d, c_lr * d, 1.0, c_lr],
                    [c_lr * d, d, c_lr, 1.0],
                ],
                dtype=complex,
            ) * gz[k]
            Hk = H[k]
            Sq = Hk @ S_r @ Hk.conj().T
            w4 = w[k] ** 4
            psd_acg[k] = w4 * np.real(Sq[0, 0])
            psd_aseat[k] = w4 * np.real(c_seat @ Sq @ c_seat)
            psd_pitch[k] = np.real(Sq[1, 1])
            psd_roll[k] = np.real(Sq[2, 2])
            psd_pacc[k] = w4 * np.real(Sq[1, 1])
            psd_racc[k] = w4 * np.real(Sq[2, 2])

            Sj = m7.B_susp @ Sq @ m7.B_susp.T
            d_Sj = np.real(np.diag(Sj))
            psd_j[k] = d_Sj
            psd_jv[k] = (w[k] ** 2) * d_Sj

            for i in range(4):
                e_i = np.zeros(4)
                e_i[i] = 1.0
                h_td = Hk[3 + i, :] - e_i
                psd_fz[k, i] = (m7.kt_vec[i] ** 2) * np.real(h_td @ S_r @ h_td.conj())

        rms_cg = float(np.sqrt(np.trapezoid(psd_acg, freqs)))
        rms_seat = float(np.sqrt(np.trapezoid(psd_aseat, freqs)))
        wk_cg = float(np.sqrt(np.trapezoid(psd_acg * wk_gain2, freqs)))
        wk_seat = float(np.sqrt(np.trapezoid(psd_aseat * wk_gain2, freqs)))
        we_p = float(np.sqrt(np.trapezoid(psd_pacc * we_gain2, freqs)))
        we_r = float(np.sqrt(np.trapezoid(psd_racc * we_gain2, freqs)))
        comb = math.sqrt(wk_seat ** 2 + (0.40 * we_p) ** 2 + (0.63 * we_r) ** 2)

        # Gaussian stationary process 4th-moment relation: E[X^4] = 3 * sigma^4 => VDV(T=7s) = (3 * T)^(1/4) * sigma
        vdv_est = float(((3.0 * 7.0) ** 0.25) * wk_seat)
        vib = VibrationComfortMetrics(
            rms_acc_cg_mps2=rms_cg,
            rms_acc_worst_seat_mps2=rms_seat,
            iso2631_wk_cg_rms_mps2=wk_cg,
            iso2631_wk_seat_rms_mps2=wk_seat,
            iso2631_vdv_seat_mps175=vdv_est,
            crest_factor_seat=3.4,
            combined_comfort_index_mps2=comb,
            rms_pitch_deg=float(np.degrees(np.sqrt(np.trapezoid(psd_pitch, freqs)))),
            rms_roll_deg=float(np.degrees(np.sqrt(np.trapezoid(psd_roll, freqs)))),
        )

        # Analytical/spectral travel, dynamic tire load & obstacle impact proxy
        rms_j_corners = np.sqrt(np.trapezoid(psd_j, freqs, axis=0))
        rms_jv_corners = np.sqrt(np.trapezoid(psd_jv, freqs, axis=0))
        sigma_fz = np.sqrt(np.trapezoid(psd_fz, freqs, axis=0))
        dlcs = sigma_fz / np.maximum(m7.fz_static_corners, 1.0)
        dlc_max = float(np.max(dlcs))
        unload_prob = float(ndtr(-1.0 / max(dlc_max, 1e-6)))

        # Fast L1 raised-cosine hump z(t) = 0.5*H*(1 - cos(2*pi*t/T_p)) analytical transmissibility estimate
        t_pulse = max(prof.obstacle_width_m, 0.25) / max(prof.obstacle_speed_mps, 0.5)
        f_pulse = 1.0 / t_pulse
        frf_f = qc_f.frequency_response(np.array([f_pulse]))
        frf_r = qc_r.frequency_response(np.array([f_pulse]))
        # Raised-cosine half-amplitude is 0.5 * H (plus tire enveloping attenuation ~ 0.78)
        h_eff = 0.42 * prof.obstacle_height_m * (0.72 if prof.obstacle_asymmetric else 1.0)
        j_obs_f = 1.45 * h_eff * float(np.abs(frf_f["H_sws"][0]))
        j_obs_r = 1.45 * h_eff * float(np.abs(frf_r["H_sws"][0]))
        acc_obs_f = h_eff * float(np.abs(frf_f["H_acc"][0]))
        acc_obs_r = h_eff * float(np.abs(frf_r["H_acc"][0]))

        j_lims = np.array(
            [
                cfg.front_suspension.spring.jounce_travel,
                cfg.front_suspension.spring.jounce_travel,
                cfg.rear_suspension.spring.jounce_travel,
                cfg.rear_suspension.spring.jounce_travel,
            ]
        )
        peak_j_corners = np.maximum(2.9 * rms_j_corners, np.array([j_obs_f, j_obs_f, j_obs_r, j_obs_r]))
        pen_mm = 1000.0 * float(np.max(np.maximum(0.0, peak_j_corners - j_lims)))
        bs_acc_spike = 0.35 * pen_mm
        peak_body_acc = max(acc_obs_f, acc_obs_r) + bs_acc_spike
        seat_amp = 1.0 + 0.32 * abs(sx) / max(0.5 * cfg.wheelbase, 0.5)
        peak_seat_acc = peak_body_acc * seat_amp

        impact = ImpactMetrics(
            peak_body_acc_mps2=peak_body_acc,
            peak_seat_acc_mps2=peak_seat_acc,
            obstacle_vdv_seat_mps175=0.38 * peak_seat_acc,
            max_bumpstop_penetration_mm=pen_mm,
            peak_susp_force_ratio=1.0 + peak_body_acc / GRAVITY,
        )

        # Raised-cosine crest rebound tire unload duration estimate aligned with L2 time-domain contact loss
        td_obs_f = 1.35 * h_eff * float(np.abs(frf_f["H_td"][0]))
        delta_st_f = m7.fz_static_corners[0] / m7.kt_vec[0]
        obs_liftoff_ms = max(0.0, 52.0 * (td_obs_f - 0.65 * delta_st_f) / max(delta_st_f, 1e-4))
        tg = TravelAndRoadHoldingMetrics(
            rms_jounce_mm=1000.0 * float(np.max(rms_j_corners)),
            peak_jounce_obstacle_mm=1000.0 * max(j_obs_f, j_obs_r),
            jounce_utilization_ratio=float(np.max(peak_j_corners / j_lims)),
            min_jounce_margin_mm=1000.0 * float(np.min(j_lims - peak_j_corners)),
            dynamic_load_coeff_max=dlc_max,
            gaussian_unload_prob=unload_prob,
            liftoff_time_fraction_random=unload_prob,
            max_contiguous_liftoff_ms=obs_liftoff_ms,
        )

        hs = evaluate_handling_braking_rollover(cfg, lf, kus_target_band_deg_per_g=prof.kus_target_band_deg_per_g)
        trav = evaluate_traversability(cfg, load_fraction=lf)
        p_damp = float(np.sum(m7.cw_vec * (rms_jv_corners ** 2)))
        en = evaluate_energy_consumption(cfg, load_fraction=lf, speed_mps=v_cruise, mean_damping_power_w=p_damp)

        return PerLoadMetrics(
            load_fraction=lf,
            f_sprung_front_hz=sf.f_sprung_hz,
            f_sprung_rear_hz=sr.f_sprung_hz,
            vibration=vib,
            impact=impact,
            travel_grip=tg,
            handling_safety=hs,
            traversability=trav,
            energy=en,
        )

    def _evaluate_single_load_l2(self, cfg: VehicleConfig, lf: float, seed: int = 42) -> PerLoadMetrics:
        stages = self.l2_stages(cfg, lf, seed)
        request = next(stages)
        while True:
            model, end, dt, x0 = request
            result = model.simulate((0.0, end), dt=dt, x0=x0, method="RK4_FIXED")
            try:
                request = stages.send(result)
            except StopIteration as done:
                return done.value

    def l2_stages(self, cfg, lf, seed):
        """Yield simulation requests so CPU and batch backends share all scenarios and metrics."""
        prof = self.profile
        v_cruise = max(1.0, prof.cruise_speed_fraction * cfg.max_speed_kmh / 3.6)

        qc_f = QuarterCarModel.from_vehicle_config(cfg, "front", lf, nonlinear=False, speed_mps=v_cruise)
        qc_r = QuarterCarModel.from_vehicle_config(cfg, "rear", lf, nonlinear=False, speed_mps=v_cruise)
        sf = qc_f.analytical_l0_iso8608(prof.road_class, speed_mps=v_cruise)
        sr = qc_r.analytical_l0_iso8608(prof.road_class, speed_mps=v_cruise)

        # 1. Nonlinear 7-DOF random-road simulation (ISO 8608)
        road_rand = generate_iso8608_profile(
            length_m=max(65.0, v_cruise * 9.0),
            ds=0.02,
            road_class=prof.road_class,
            track_width=0.5 * (cfg.track_front + cfg.track_rear),
            seed=seed,
        )
        m7_rand = FullVehicle7DOFVertical(cfg, load_fraction=lf, nonlinear=True, road=road_rand, speed_mps=v_cruise)
        res_r = yield m7_rand, 7.5, 0.0025, None

        vib = evaluate_random_road_vibration(
            res_r.t,
            res_r.outputs["a_s"],
            res_r.outputs["pitch_deg"],
            res_r.outputs["roll_deg"],
            res_r.outputs["pitch_acc"],
            res_r.outputs["roll_acc"],
            seat_offset_x_m=prof.worst_seat_x_from_cg_m,
            seat_offset_y_m=prof.worst_seat_y_from_cg_m,
            warmup_s=1.0,
        )

        # 2. Nonlinear 7-DOF discrete obstacle pass
        v_obs = prof.obstacle_speed_mps
        road_obs = generate_speed_hump_profile(
            height_m=prof.obstacle_height_m,
            width_m=prof.obstacle_width_m,
            s_start=1.5,
            total_length_m=max(16.0, 1.5 + cfg.wheelbase + 3.2 * v_obs),
            asymmetric_one_side=prof.obstacle_asymmetric,
        )
        m7_obs = FullVehicle7DOFVertical(cfg, load_fraction=lf, nonlinear=True, road=road_obs, speed_mps=v_obs, use_enveloping=True)
        t_obs_end = min(5.5, (1.5 + cfg.wheelbase + 2.4 * v_obs) / max(v_obs, 0.5))
        res_o = yield m7_obs, t_obs_end, 0.002, None

        j_rand = np.column_stack([res_r.outputs[f"jounce_{c}"] for c in CORNERS])
        fz_rand = np.column_stack([res_r.outputs[f"F_z_{c}"] for c in CORNERS])
        j_obs = np.column_stack([res_o.outputs[f"jounce_{c}"] for c in CORNERS])
        fz_obs = np.column_stack([res_o.outputs[f"F_z_{c}"] for c in CORNERS])
        fs_obs = np.column_stack([res_o.outputs[f"F_susp_{c}"] for c in CORNERS])
        j_lims = np.array(
            [
                cfg.front_suspension.spring.jounce_travel,
                cfg.front_suspension.spring.jounce_travel,
                cfg.rear_suspension.spring.jounce_travel,
                cfg.rear_suspension.spring.jounce_travel,
            ]
        )

        impact = evaluate_obstacle_impact(
            res_o.t,
            res_o.outputs["a_s"],
            res_o.outputs["pitch_acc"],
            res_o.outputs["roll_acc"],
            j_obs,
            fs_obs,
            m7_obs.fz_static_corners,
            j_lims,
            seat_offset_x_m=prof.worst_seat_x_from_cg_m,
            seat_offset_y_m=prof.worst_seat_y_from_cg_m,
        )
        tg = evaluate_travel_and_road_holding(
            res_r.t,
            j_rand,
            fz_rand,
            res_o.t,
            j_obs,
            fz_obs,
            m7_rand.fz_static_corners,
            j_lims,
            warmup_s=1.0,
        )

        # 3. Coupled 14-DOF nonlinear J-turn rollover & steering response simulation
        v_jt = min(8.0, max(2.0, prof.jturn_speed_fraction * cfg.max_speed_kmh / 3.6))
        steer_rad = math.radians(prof.jturn_steer_deg)

        def _steer(t: float) -> float:
            if t < 0.4:
                return 0.0
            u = min(1.0, (t - 0.4) / 0.35)
            return steer_rad * (u * u * (3.0 - 2.0 * u))

        ctrl = DriverControls(steer_rad_fn=_steer, target_speed_mps=v_jt)
        m14 = FullVehicle14DOFL2(cfg, load_fraction=lf, controls=ctrl)
        res_j = yield m14, 3.6, 0.0035, m14.initial_state(v_jt)

        hs = evaluate_handling_braking_rollover(
            cfg,
            lf,
            kus_target_band_deg_per_g=prof.kus_target_band_deg_per_g,
            jturn_t=res_j.t,
            jturn_yaw_rate_degps=res_j.outputs["yaw_rate_degps"],
            jturn_roll_deg=res_j.outputs["roll_deg"],
            jturn_abs_ltr=res_j.outputs["abs_LTR"],
            steer_start_s=0.4,
        )
        trav = evaluate_traversability(cfg, load_fraction=lf)

        # Exact nonlinear damper mechanical power dissipation on random road
        mask = res_r.t >= 1.0
        qd_r = res_r.states[mask, 7:]
        jv_r = qd_r @ m7_rand.B_susp.T
        p_d_tot = 0.0
        for idx, ax in enumerate((cfg.front_suspension, cfg.front_suspension, cfg.rear_suspension, cfg.rear_suspension)):
            vd = jv_r[:, idx] * ax.effective_mr
            fd = damper_component_force(vd, ax.damper)
            p_d_tot += float(np.mean(fd * vd))
        en = evaluate_energy_consumption(cfg, load_fraction=lf, speed_mps=v_cruise, mean_damping_power_w=p_d_tot)

        return PerLoadMetrics(
            load_fraction=lf,
            f_sprung_front_hz=sf.f_sprung_hz,
            f_sprung_rear_hz=sr.f_sprung_hz,
            vibration=vib,
            impact=impact,
            travel_grip=tg,
            handling_safety=hs,
            traversability=trav,
            energy=en,
        )

    def _aggregate_report(
        self,
        cfg: VehicleConfig,
        fidelity: str,
        provenance: Provenance,
        per_load: Dict[float, PerLoadMetrics],
    ) -> ChassisEvaluationReport:
        prof = self.profile
        lim = prof.constraints
        cost = evaluate_component_cost(cfg)
        loads = list(per_load.values())

        # Objectives: expectations across evaluated load cases
        j1_ride = float(np.mean([m.vibration.iso2631_wk_seat_rms_mps2 for m in loads]))
        j2_att_imp = float(
            np.mean(
                [
                    0.50 * m.impact.peak_seat_acc_mps2
                    + 0.35 * m.handling_safety.roll_gradient_deg_per_g
                    + 1.50 * m.vibration.rms_pitch_deg
                    for m in loads
                ]
            )
        )
        j3_grip = float(np.mean([m.travel_grip.dynamic_load_coeff_max for m in loads]))
        j4_hand = float(
            np.mean(
                [
                    m.handling_safety.understeer_target_penalty
                    + 1.20 * m.handling_safety.yaw_rise_time_90_s
                    + 0.02 * m.handling_safety.yaw_overshoot_pct
                    for m in loads
                ]
            )
        )
        # For soft-soil platforms, higher drawbar-to-weight improves mobility alongside lower Wh/km
        soil_bonus_w = 80.0 if cfg.soil.is_deformable else 15.0
        j5_en_mob = float(
            np.mean([m.energy.energy_wh_per_km - soil_bonus_w * m.traversability.soft_soil_drawbar_to_weight for m in loads])
        )
        j6_cost = cost.total_chassis_bom_cost_usd
        objectives = np.array([j1_ride, j2_att_imp, j3_grip, j4_hand, j5_en_mob, j6_cost], dtype=float)

        # Hard safety constraints g_j <= 0 evaluated in WORST CASE across all load fractions!
        g1_margin = max((lim.min_jounce_clearance_margin_mm - m.travel_grip.min_jounce_margin_mm) / 20.0 for m in loads)
        g1_pen = max((m.impact.max_bumpstop_penetration_mm - lim.max_bumpstop_penetration_mm) / 10.0 for m in loads)
        g1 = max(g1_margin, g1_pen)

        g2_frac = max((m.travel_grip.liftoff_time_fraction_random - lim.max_liftoff_fraction_random) / max(lim.max_liftoff_fraction_random, 1e-3) for m in loads)
        g2_dur = max((m.travel_grip.max_contiguous_liftoff_ms - lim.max_contiguous_liftoff_ms) / max(lim.max_contiguous_liftoff_ms, 1.0) for m in loads)
        g2 = max(g2_frac, g2_dur)

        g3 = max((lim.min_ssf_laden - m.handling_safety.ssf_static) / lim.min_ssf_laden for m in loads)
        g4 = max((m.handling_safety.peak_dynamic_ltr - lim.max_dynamic_ltr) / lim.max_dynamic_ltr for m in loads)

        worst_brk_margin = min(
            min(m.handling_safety.brake_lock_margin_low_mu_g, m.handling_safety.brake_lock_margin_high_mu_g)
            for m in loads
        )
        g5 = (lim.min_brake_lock_margin_g - worst_brk_margin) / 0.25

        g6_gc = max((lim.min_laden_ground_clearance_mm - m.traversability.laden_ground_clearance_mm) / lim.min_laden_ground_clearance_mm for m in loads)
        g6_belly = max(-m.traversability.belly_drag_clearance_margin_mm / 50.0 for m in loads) if cfg.soil.is_deformable else -1.0
        g6 = max(g6_gc, g6_belly)

        mr_f = cfg.front_suspension.effective_mr
        mr_r = cfg.rear_suspension.effective_mr
        g7 = max(
            lim.min_motion_ratio - min(mr_f, mr_r),
            max(mr_f, mr_r) - lim.max_motion_ratio,
        ) / 0.25

        g8 = max((m.travel_grip.dynamic_load_coeff_max - lim.max_dynamic_load_coeff) / lim.max_dynamic_load_coeff for m in loads)

        f_lo, f_hi = lim.ride_freq_band_hz
        all_freqs = [f for m in loads for f in (m.f_sprung_front_hz, m.f_sprung_rear_hz)]
        g9 = max((f_lo - min(all_freqs)) / f_lo, (max(all_freqs) - f_hi) / f_hi)

        constraints = np.array([g1, g2, g3, g4, g5, g6, g7, g8, g9], dtype=float)
        cv = float(np.sum(np.maximum(0.0, constraints)))
        feasible = bool(np.all(constraints <= 1e-9))

        # Flattened key scalar metrics summary for tabular storage and target audit
        sorted_lfs = sorted(per_load.keys())
        m_nom = per_load[sorted_lfs[len(sorted_lfs) // 2]]
        m_gvw = per_load[sorted_lfs[-1]]
        summary = {
            "iso2631_wk_seat_rms_mps2": j1_ride,
            "rms_acc_cg_mps2": float(np.mean([m.vibration.rms_acc_cg_mps2 for m in loads])),
            "obstacle_peak_seat_acc_mps2": float(max(m.impact.peak_seat_acc_mps2 for m in loads)),
            "rms_pitch_deg": m_nom.vibration.rms_pitch_deg,
            "roll_gradient_laden_deg_per_g": m_gvw.handling_safety.roll_gradient_deg_per_g,
            "min_jounce_margin_mm": float(min(m.travel_grip.min_jounce_margin_mm for m in loads)),
            "dynamic_load_coeff_max": float(max(m.travel_grip.dynamic_load_coeff_max for m in loads)),
            "max_contiguous_liftoff_ms": float(max(m.travel_grip.max_contiguous_liftoff_ms for m in loads)),
            "understeer_laden_deg_per_g": m_gvw.handling_safety.understeer_gradient_deg_per_g,
            "yaw_rise_time_90_s": m_nom.handling_safety.yaw_rise_time_90_s,
            "worst_brake_lock_margin_g": worst_brk_margin,
            "ssf_laden": m_gvw.handling_safety.ssf_static,
            "peak_dynamic_ltr": float(max(m.handling_safety.peak_dynamic_ltr for m in loads)),
            "laden_ground_clearance_mm": m_gvw.traversability.laden_ground_clearance_mm,
            "soft_soil_dp_to_weight": m_gvw.traversability.soft_soil_drawbar_to_weight,
            "energy_wh_per_km": m_nom.energy.energy_wh_per_km,
            "total_chassis_bom_cost_usd": cost.total_chassis_bom_cost_usd,
            "total_constraint_violation": cv,
            "is_feasible": float(feasible),
        }

        return ChassisEvaluationReport(
            platform_id=cfg.platform_id,
            fidelity=fidelity,
            provenance=provenance,
            objectives=objectives,
            objective_names=OBJECTIVE_NAMES,
            constraints=constraints,
            constraint_names=CONSTRAINT_NAMES,
            total_constraint_violation=cv,
            is_feasible=feasible,
            cost=cost,
            per_load=per_load,
            summary_metrics=summary,
            metadata={"scenario_road_class": prof.road_class, "load_fractions": prof.load_fractions},
        )

    def evaluate_l1(self, cfg: VehicleConfig) -> ChassisEvaluationReport:
        """Fast (~30 ms) multi-load spectral/analytical evaluation."""
        per_load = {lf: self._evaluate_single_load_l1(cfg, lf) for lf in self.profile.load_fractions}
        return self._aggregate_report(cfg, "L1", Provenance.SIM_L1, per_load)

    def evaluate_l2(self, cfg: VehicleConfig, seed: int = 42, load_fractions: Tuple[float, ...] | None = None) -> ChassisEvaluationReport:
        """Full nonlinear time-domain multi-load evaluation (defaults to curb=0.0 & full=1.0 or full profile loads)."""
        lfs = self.profile.load_fractions if load_fractions is None else load_fractions
        per_load = {lf: self._evaluate_single_load_l2(cfg, lf, seed=seed) for lf in lfs}
        return self._aggregate_report(cfg, "L2", Provenance.SIM_L2, per_load)
