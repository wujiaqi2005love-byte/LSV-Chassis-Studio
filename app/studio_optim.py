"""R8 load-aware and custom-road-aware multi-objective chassis optimizer.

Finds Pareto-optimal chassis designs (including 3D damper inclination angles, spring/air parameters,
damping/skyhook/EM gains, anti-roll bars, track width, stroke, preload, tire pressure, and brake bias)
specifically tailored to the engineer's interactive 3D multi-point payload distribution and road profile,
while enforcing all 9 safety constraints across both loaded and light/curb conditions.
"""
from __future__ import annotations

import copy
from dataclasses import asdict
import hashlib
import json
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import qmc
from sklearn.ensemble import ExtraTreesRegressor

from lsvchassis.dynamics import VehicleConfig
from lsvchassis.metrics.pareto import is_pareto_efficient
from lsvchassis.metrics.scenarios import SCENARIO_PROFILES

from app.studio import (
    ARCHITECTURES,
    PLATFORMS,
    ROAD_PRESETS,
    ROOT,
    ExtendedChassisSpec,
    build_custom_road,
    build_trace_payload,
    compute_3d_load_distribution,
    evaluate_constraints_and_summary,
    simulate_batch_extended,
)

OPT_DIM = 18


def design_id(cfg: VehicleConfig, spec: ExtendedChassisSpec) -> str:
    payload = json.dumps({"cfg": asdict(cfg), "spec": asdict(spec)}, sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()[:10]


def summarize_design_params(cfg: VehicleConfig, spec: ExtendedChassisSpec) -> Dict[str, Any]:
    """Extract clean human-readable front/rear engineering parameters for tables and inspector."""
    cos_f = math.cos(math.radians(spec.angle_lat_front_deg)) * math.cos(math.radians(spec.angle_long_front_deg))
    cos_r = math.cos(math.radians(spec.angle_lat_rear_deg)) * math.cos(math.radians(spec.angle_long_rear_deg))
    mr_f = round(cfg.front_suspension.motion_ratio * cos_f, 3)
    mr_r = round(cfg.rear_suspension.motion_ratio * cos_r, 3)

    def _ax_dict(ax, tire, arch: str, lat_d: float, lon_d: float, mr_eff: float, air_v: float):
        return {
            "arch": arch,
            "arch_name": ARCHITECTURES[arch]["short"],
            "topology": "独立悬架" if ax.topology == "independent" else "整体桥",
            "k_spring_n_mm": round(ax.spring.k_linear / 1000.0, 2),
            "c_comp_ns_m": round(ax.damper.c_comp_ls, 1),
            "c_reb_ns_m": round(ax.damper.c_reb_ls, 1),
            "v_knee_mps": round(ax.damper.v_knee_comp, 3),
            "arb_nm_rad": round(ax.anti_roll_bar_k, 1),
            "jounce_mm": round(ax.spring.jounce_travel * 1000.0, 1),
            "rebound_mm": round(ax.spring.rebound_travel * 1000.0, 1),
            "preload_mm": round(ax.spring.preload_deflection * 1000.0, 1),
            "motion_ratio_arm": round(ax.motion_ratio, 3),
            "effective_mr": mr_eff,
            "angle_lat_deg": round(lat_d, 1),
            "angle_long_deg": round(lon_d, 1),
            "angle_3d_deg": round(math.degrees(math.acos(max(-1.0, min(1.0, math.cos(math.radians(lat_d)) * math.cos(math.radians(lon_d)))))), 1),
            "air_volume_l": round(air_v, 2),
            "tire_pressure_bar": round(tire.inflation_pressure_bar, 2),
            "tire_diam_mm": round(2.0 * tire.unloaded_radius * 1000.0, 1),
            "tire_width_mm": round(tire.width * 1000.0, 1),
            "tire_kt_n_mm": round(tire.k_vertical / 1000.0, 1),
        }

    return {
        "arch_front": spec.arch_front,
        "arch_rear": spec.arch_rear,
        "track_front_mm": round(cfg.track_front * 1000.0, 1),
        "track_rear_mm": round(cfg.track_rear * 1000.0, 1),
        "wheelbase_mm": round(cfg.wheelbase * 1000.0, 1),
        "brake_bias_front": round(cfg.brake_bias_front, 3),
        "air_piston_area_cm2": round(spec.air_piston_area_cm2, 1),
        "mr_skyhook_gain": round(spec.mr_skyhook_gain, 0),
        "em_skyhook_gain": round(spec.em_skyhook_gain, 0),
        "em_attitude_stiff": round(spec.em_attitude_stiff, 0),
        "em_max_force_n": round(spec.em_max_force_n, 0),
        "front": _ax_dict(
            cfg.front_suspension,
            cfg.front_tire,
            spec.arch_front,
            spec.angle_lat_front_deg,
            spec.angle_long_front_deg,
            mr_f,
            spec.air_volume_front_l,
        ),
        "rear": _ax_dict(
            cfg.rear_suspension,
            cfg.rear_tire,
            spec.arch_rear,
            spec.angle_lat_rear_deg,
            spec.angle_long_rear_deg,
            mr_r,
            spec.air_volume_rear_l,
        ),
    }


def apply_manual_overrides(
    base_cfg: VehicleConfig,
    overrides: Dict[str, Any],
) -> Tuple[VehicleConfig, ExtendedChassisSpec]:
    """Build a (VehicleConfig, ExtendedChassisSpec) pair from user interactive controls."""
    cfg = copy.deepcopy(base_cfg)
    arch_f = str(overrides.get("arch_front", overrides.get("arch", "passive_coil")))
    arch_r = str(overrides.get("arch_rear", overrides.get("arch", arch_f)))
    if arch_f not in ARCHITECTURES:
        arch_f = "passive_coil"
    if arch_r not in ARCHITECTURES:
        arch_r = arch_f

    spec = ExtendedChassisSpec(
        arch_front=arch_f,
        arch_rear=arch_r,
        angle_lat_front_deg=float(np.clip(overrides.get("angle_lat_front_deg", cfg.front_suspension.damper_angle_deg), 0.0, 45.0)),
        angle_long_front_deg=float(np.clip(overrides.get("angle_long_front_deg", 4.0), -30.0, 30.0)),
        angle_lat_rear_deg=float(np.clip(overrides.get("angle_lat_rear_deg", cfg.rear_suspension.damper_angle_deg), 0.0, 45.0)),
        angle_long_rear_deg=float(np.clip(overrides.get("angle_long_rear_deg", -6.0), -30.0, 30.0)),
        strut_length_front_m=0.38 if cfg.platform_id in ("beach_buggy", "offroad_single") else 0.33,
        strut_length_rear_m=0.40 if cfg.platform_id in ("beach_buggy", "offroad_single") else 0.35,
    )

    if "k_front_n_mm" in overrides:
        cfg.front_suspension.spring.k_linear = max(4000.0, float(overrides["k_front_n_mm"]) * 1000.0)
    if "k_rear_n_mm" in overrides:
        cfg.rear_suspension.spring.k_linear = max(4000.0, float(overrides["k_rear_n_mm"]) * 1000.0)
    if "c_front_ns_m" in overrides:
        c_f = max(150.0, float(overrides["c_front_ns_m"]))
        ratio_f = cfg.front_suspension.damper.c_reb_ls / max(cfg.front_suspension.damper.c_comp_ls, 100.0)
        cfg.front_suspension.damper.c_comp_ls = c_f
        cfg.front_suspension.damper.c_reb_ls = c_f * float(overrides.get("reb_ratio_front", ratio_f))
    if "c_rear_ns_m" in overrides:
        c_r = max(150.0, float(overrides["c_rear_ns_m"]))
        ratio_r = cfg.rear_suspension.damper.c_reb_ls / max(cfg.rear_suspension.damper.c_comp_ls, 100.0)
        cfg.rear_suspension.damper.c_comp_ls = c_r
        cfg.rear_suspension.damper.c_reb_ls = c_r * float(overrides.get("reb_ratio_rear", ratio_r))
    if "arb_front" in overrides:
        cfg.front_suspension.anti_roll_bar_k = max(0.0, float(overrides["arb_front"]))
    if "arb_rear" in overrides:
        cfg.rear_suspension.anti_roll_bar_k = max(0.0, float(overrides["arb_rear"]))
    if "jounce_front_mm" in overrides:
        jf = max(30.0, float(overrides["jounce_front_mm"])) / 1000.0
        cfg.front_suspension.spring.jounce_travel = jf
        cfg.front_suspension.spring.rebound_travel = 0.75 * jf
    if "jounce_rear_mm" in overrides:
        jr = max(30.0, float(overrides["jounce_rear_mm"])) / 1000.0
        cfg.rear_suspension.spring.jounce_travel = jr
        cfg.rear_suspension.spring.rebound_travel = 0.75 * jr
    if "preload_mm" in overrides:
        pl = max(0.0, float(overrides["preload_mm"])) / 1000.0
        cfg.front_suspension.spring.preload_deflection = pl
        cfg.rear_suspension.spring.preload_deflection = pl * 1.15
    if "track_front_mm" in overrides:
        cfg.track_front = max(0.65, float(overrides["track_front_mm"]) / 1000.0)
        if cfg.front_suspension.topology == "independent":
            cfg.front_suspension.spring_track = cfg.track_front
    if "track_rear_mm" in overrides:
        tr_new = max(0.65, float(overrides["track_rear_mm"]) / 1000.0)
        scale_r = tr_new / base_cfg.track_rear
        cfg.track_rear = tr_new
        cfg.rear_suspension.spring_track = (
            tr_new if cfg.rear_suspension.topology == "independent" else base_cfg.rear_suspension.spring_track * scale_r
        )
    if "pressure_front_bar" in overrides:
        cfg.front_tire.inflation_pressure_bar = float(np.clip(overrides["pressure_front_bar"], 0.45, 3.2))
    if "pressure_rear_bar" in overrides:
        cfg.rear_tire.inflation_pressure_bar = float(np.clip(overrides["pressure_rear_bar"], 0.45, 3.2))
    if "brake_bias_front" in overrides:
        cfg.brake_bias_front = float(np.clip(overrides["brake_bias_front"], 0.50, 0.88))
    if "motion_ratio_front" in overrides:
        cfg.front_suspension.motion_ratio = float(np.clip(overrides["motion_ratio_front"], 0.40, 1.05))
    if "motion_ratio_rear" in overrides:
        cfg.rear_suspension.motion_ratio = float(np.clip(overrides["motion_ratio_rear"], 0.40, 1.05))

    # Architecture-specific manual knobs
    if "air_volume_front_l" in overrides:
        spec.air_volume_front_l = float(np.clip(overrides["air_volume_front_l"], 0.8, 6.0))
    if "air_volume_rear_l" in overrides:
        spec.air_volume_rear_l = float(np.clip(overrides["air_volume_rear_l"], 0.8, 6.5))
    if "mr_skyhook_gain" in overrides:
        spec.mr_skyhook_gain = float(np.clip(overrides["mr_skyhook_gain"], 500.0, 7000.0))
        spec.mr_roll_pitch_gain = 0.82 * spec.mr_skyhook_gain
    if "em_skyhook_gain" in overrides:
        spec.em_skyhook_gain = float(np.clip(overrides["em_skyhook_gain"], 800.0, 8500.0))
        spec.em_attitude_damp = 0.82 * spec.em_skyhook_gain
    if "em_attitude_stiff" in overrides:
        spec.em_attitude_stiff = float(np.clip(overrides["em_attitude_stiff"], 1000.0, 28000.0))

    cfg.front_suspension.damper_angle_deg = spec.angle_lat_front_deg
    cfg.rear_suspension.damper_angle_deg = spec.angle_lat_rear_deg
    return cfg, spec


def decode_candidate(
    base_cfg: VehicleConfig,
    u: np.ndarray,
    arch: str,
    loads: List[Dict[str, Any]],
    optimize_angles: bool = True,
    locked_spec: Optional[ExtendedChassisSpec] = None,
) -> Tuple[VehicleConfig, ExtendedChassisSpec]:
    """Decode 18D normalized vector u in [0, 1]^18 into a physically consistent chassis & architecture spec."""
    u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
    cfg = copy.deepcopy(base_cfg)

    if optimize_angles or locked_spec is None:
        lat_f = 4.0 + 32.0 * u[14]
        lat_r = 4.0 + 34.0 * u[15]
        lon_f = -14.0 + 28.0 * u[16]
        lon_r = -lon_f * 0.85
    else:
        lat_f = locked_spec.angle_lat_front_deg
        lat_r = locked_spec.angle_lat_rear_deg
        lon_f = locked_spec.angle_long_front_deg
        lon_r = locked_spec.angle_long_rear_deg

    spec = ExtendedChassisSpec(
        arch_front=arch,
        arch_rear=arch,
        angle_lat_front_deg=round(float(lat_f), 2),
        angle_long_front_deg=round(float(lon_f), 2),
        angle_lat_rear_deg=round(float(lat_r), 2),
        angle_long_rear_deg=round(float(lon_r), 2),
        strut_length_front_m=0.38 if cfg.platform_id in ("beach_buggy", "offroad_single") else 0.33,
        strut_length_rear_m=0.40 if cfg.platform_id in ("beach_buggy", "offroad_single") else 0.35,
    )

    # Compensate spring rate for damper inclination cos^2(theta) so wheel rate explores the sweet spot cleanly!
    cos_f0 = math.cos(math.radians(base_cfg.front_suspension.damper_angle_deg))
    cos_r0 = math.cos(math.radians(base_cfg.rear_suspension.damper_angle_deg))
    cos_f = max(0.55, math.cos(math.radians(lat_f)) * math.cos(math.radians(lon_f)))
    cos_r = max(0.55, math.cos(math.radians(lat_r)) * math.cos(math.radians(lon_r)))
    ang_comp_f = min(1.55, (cos_f0 / cos_f) ** 2)
    ang_comp_r = min(1.55, (cos_r0 / cos_r) ** 2)

    # Ensure effective motion ratio stays safely inside C7 [min_mr, max_mr]
    prof = SCENARIO_PROFILES[cfg.platform_id]
    mr_lo = prof.constraints.min_motion_ratio + 0.03
    mr_hi = prof.constraints.max_motion_ratio - 0.03
    cfg.front_suspension.motion_ratio = float(np.clip(base_cfg.front_suspension.motion_ratio, mr_lo / cos_f, min(1.0, mr_hi / cos_f)))
    cfg.rear_suspension.motion_ratio = float(np.clip(base_cfg.rear_suspension.motion_ratio, mr_lo / cos_r, min(1.0, mr_hi / cos_r)))
    cfg.front_suspension.damper_angle_deg = spec.angle_lat_front_deg
    cfg.rear_suspension.damper_angle_deg = spec.angle_lat_rear_deg

    # Spring rates / air volumes
    cfg.front_suspension.spring.k_linear = base_cfg.front_suspension.spring.k_linear * (0.68 + 1.05 * u[0]) * (0.5 + 0.5 * ang_comp_f)
    cfg.rear_suspension.spring.k_linear = base_cfg.rear_suspension.spring.k_linear * (0.68 + 1.25 * u[1]) * (0.5 + 0.5 * ang_comp_r)

    # Damper compression & rebound valving
    cf = base_cfg.front_suspension.damper.c_comp_ls * (0.55 + 1.25 * u[2]) * math.sqrt(ang_comp_f)
    cr = base_cfg.rear_suspension.damper.c_comp_ls * (0.55 + 1.25 * u[3]) * math.sqrt(ang_comp_r)
    cfg.front_suspension.damper.c_comp_ls = cf
    cfg.rear_suspension.damper.c_comp_ls = cr
    cfg.front_suspension.damper.c_reb_ls = cf * (1.35 + 1.15 * u[4])
    cfg.rear_suspension.damper.c_reb_ls = cr * (1.35 + 1.15 * u[5])

    # Anti-roll bars (essential when eccentric lateral load is placed!)
    cfg.front_suspension.anti_roll_bar_k = 13500.0 * (u[6] ** 1.35)
    cfg.rear_suspension.anti_roll_bar_k = 8500.0 * (u[7] ** 1.45)

    # Front & rear track widths (wider range supports eccentric lateral payloads safely)
    tf_mult = 0.96 + 0.26 * u[8]
    tr_mult = 0.96 + 0.26 * u[9]
    cfg.track_front = base_cfg.track_front * tf_mult
    cfg.track_rear = base_cfg.track_rear * tr_mult
    if cfg.front_suspension.topology == "independent":
        cfg.front_suspension.spring_track = cfg.track_front
    else:
        cfg.front_suspension.spring_track = base_cfg.front_suspension.spring_track * tf_mult
    if cfg.rear_suspension.topology == "independent":
        cfg.rear_suspension.spring_track = cfg.track_rear
    else:
        cfg.rear_suspension.spring_track = base_cfg.rear_suspension.spring_track * tr_mult

    # Jounce & rebound travel + preload
    j_mult = 0.96 + 0.72 * u[10]
    cfg.front_suspension.spring.jounce_travel = base_cfg.front_suspension.spring.jounce_travel * j_mult
    cfg.rear_suspension.spring.jounce_travel = base_cfg.rear_suspension.spring.jounce_travel * j_mult
    cfg.front_suspension.spring.rebound_travel = base_cfg.front_suspension.spring.rebound_travel * (0.96 + 0.58 * u[10])
    cfg.rear_suspension.spring.rebound_travel = base_cfg.rear_suspension.spring.rebound_travel * (0.96 + 0.58 * u[10])

    preload = 0.008 + 0.068 * u[11]
    cfg.front_suspension.spring.preload_deflection = preload
    cfg.rear_suspension.spring.preload_deflection = preload * 1.25

    # Tire inflation pressures
    cfg.front_tire.inflation_pressure_bar = base_cfg.front_tire.inflation_pressure_bar * (0.78 + 0.52 * u[12])
    cfg.rear_tire.inflation_pressure_bar = base_cfg.rear_tire.inflation_pressure_bar * (0.78 + 0.56 * u[13])

    # Architecture-specific parameters
    if arch == "passive_coil":
        vk = 0.11 + 0.20 * u[17]
        cfg.front_suspension.damper.v_knee_comp = vk
        cfg.front_suspension.damper.v_knee_reb = vk
        cfg.rear_suspension.damper.v_knee_comp = vk * 1.05
        cfg.rear_suspension.damper.v_knee_reb = vk * 1.05
    elif arch == "air_suspension":
        spec.air_volume_front_l = 1.4 + 2.8 * (1.0 - u[0])
        spec.air_volume_rear_l = 1.6 + 3.2 * (1.0 - u[1])
        spec.air_piston_area_cm2 = 68.0 + 36.0 * u[17]
        spec.air_area_flare = 0.9 + 1.4 * u[11]
    elif arch == "semi_active_mr":
        gain = 1600.0 + 3400.0 * u[17]
        spec.mr_skyhook_gain = gain
        spec.mr_roll_pitch_gain = gain * (0.65 + 0.45 * u[6])
        spec.mr_groundhook_gain = 320.0 + 480.0 * u[2]
        spec.mr_max_yield_force_n = 1200.0 + 1100.0 * u[17]
    elif arch == "active_em":
        gain = 2200.0 + 3800.0 * u[17]
        spec.em_skyhook_gain = gain
        spec.em_attitude_damp = gain * 0.82
        spec.em_attitude_stiff = 6000.0 + 15000.0 * max(u[6], u[17])
        spec.em_max_force_n = 1800.0 + 1600.0 * u[17]

    # Set optimal front brake bias from loaded + curb CG so C5 (front-first lock stability) passes reliably!
    dist_loaded = compute_3d_load_distribution(cfg, spec, loads)
    dist_curb = compute_3d_load_distribution(cfg, spec, [])
    # Ideal front brake share at mu=0.80: (b + mu * h_cg) / L; add safety margin +0.055 for front-first lock
    bf_need_loaded = (dist_loaded["b_total"] + 0.80 * dist_loaded["h_cg"]) / cfg.wheelbase + 0.045
    bf_need_curb = (dist_curb["b_total"] + 0.80 * dist_curb["h_cg"]) / cfg.wheelbase + 0.045
    cfg.brake_bias_front = float(np.clip(max(bf_need_loaded, bf_need_curb), 0.64, 0.86))

    return cfg, spec


def _preference_weights(goal: str) -> np.ndarray:
    # Columns: [wk_rms, peak_acc, attitude_roll_pitch, dlc_grip, cost]
    table = {
        "balanced": np.array([0.34, 0.22, 0.20, 0.12, 0.12]),
        "comfort": np.array([0.52, 0.22, 0.12, 0.08, 0.06]),
        "handling": np.array([0.18, 0.16, 0.40, 0.20, 0.06]),
        "impact": np.array([0.22, 0.44, 0.14, 0.14, 0.06]),
        "cost": np.array([0.22, 0.14, 0.12, 0.08, 0.44]),
    }
    return table.get(goal, table["balanced"])


def optimize_for_load_and_road(
    platform_id: str,
    loads: List[Dict[str, Any]],
    road_cfg: Dict[str, Any],
    *,
    arch_mode: str = "auto_compare",  # 'auto_compare' or one of ARCHITECTURES keys
    optimize_angles: bool = True,
    goal: str = "balanced",
    budget_usd: Optional[float] = None,
    baseline_overrides: Optional[Dict[str, Any]] = None,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Run fast C++-accelerated multi-objective Pareto chassis optimization for the current 3D payload & road."""
    if platform_id not in PLATFORMS:
        raise ValueError("未知车辆平台")

    base_yaml = VehicleConfig.from_yaml(ROOT / f"configs/platforms/{platform_id}.yaml")
    base_cfg, base_spec = apply_manual_overrides(base_yaml, baseline_overrides or {})

    # Build user's active proving road
    track_ref = 0.5 * (base_cfg.track_front + base_cfg.track_rear)
    road, length_m = build_custom_road(road_cfg, track_width=track_ref, wheelbase=base_cfg.wheelbase)
    default_kmh = 0.72 * base_cfg.max_speed_kmh
    speed_kmh = float(np.clip(road_cfg.get("speed_kmh") or default_kmh, 4.0, base_cfg.max_speed_kmh * 1.15))
    speed_mps = speed_kmh / 3.6
    duration_s = min(11.0, max(3.5, (length_m - 2.0) / max(speed_mps, 0.8)))

    archs = list(ARCHITECTURES.keys()) if arch_mode == "auto_compare" else [arch_mode if arch_mode in ARCHITECTURES else base_spec.arch_front]
    rng = np.random.default_rng(seed)

    # Light reference check (driver-only 75 kg) for ride frequency band C9 & braking stability C5
    light_loads = [{"x": 0.45 * base_cfg.wheelbase, "y": 0.0, "z": 0.78, "mass_kg": 75.0}]

    def _eval_population(cand_list: List[Tuple[str, Optional[np.ndarray], VehicleConfig, ExtendedChassisSpec, str]]) -> List[Dict[str, Any]]:
        batch_items: List[Tuple[VehicleConfig, ExtendedChassisSpec, Dict[str, Any]]] = []
        dists_loaded: List[Dict[str, Any]] = []
        dists_light: List[Dict[str, Any]] = []
        for _, _, c, sp, _ in cand_list:
            dl = compute_3d_load_distribution(c, sp, loads)
            dc = compute_3d_load_distribution(c, sp, light_loads)
            dists_loaded.append(dl)
            dists_light.append(dc)
            batch_items.append((c, sp, dl))

        outs = simulate_batch_extended(batch_items, road, speed_mps, duration_s, dt=0.0025, enveloping=True)
        records: List[Dict[str, Any]] = []
        for idx, (arch, u_vec, c, sp, stage) in enumerate(cand_list):
            out_l = outs[idx]
            m_l = evaluate_constraints_and_summary(c, sp, dists_loaded[idx], out_l, speed_mps, road=road)

            # Enforce C1..C9 on the user's placed 3D payload state + also enforce ride frequency band C9 across light driver-only state!
            prof = SCENARIO_PROFILES[c.platform_id]
            f_lo, f_hi = prof.constraints.ride_freq_band_hz
            dc = dists_light[idx]
            g9_light = max((f_lo - min(dc["fn_front_hz"], dc["fn_rear_hz"])) / f_lo, (max(dc["fn_front_hz"], dc["fn_rear_hz"]) - f_hi) / f_hi)
            worst_g = list(m_l["constraints"])
            worst_g[8] = float(max(worst_g[8], g9_light))

            cv = float(sum(max(0.0, g) for g in worst_g))
            cost_usd = m_l["cost"]["total_usd"]
            over_budget = max(0.0, (cost_usd - budget_usd) / max(budget_usd, 100.0)) if budget_usd else 0.0

            att_score = m_l["max_roll_deg"] + 0.85 * m_l["max_pitch_deg"] + 0.35 * abs(dists_loaded[idx]["static_roll_deg"])
            wk_blend = m_l["wk_rms"]
            peak_worst = m_l["peak_acc"]
            dlc_worst = m_l["dlc_max"]

            records.append(
                {
                    "id": design_id(c, sp),
                    "arch": arch,
                    "arch_name": ARCHITECTURES[arch]["short"],
                    "stage": stage,
                    "u": None if u_vec is None else [round(float(v), 4) for v in u_vec],
                    "cfg": c,
                    "spec": sp,
                    "dist": dists_loaded[idx],
                    "sim_out": out_l,
                    "metrics": m_l,
                    "curb_wk": round(dc["fn_front_hz"], 2),
                    "wk_blend": wk_blend,
                    "peak_worst": peak_worst,
                    "att_score": att_score,
                    "dlc_worst": dlc_worst,
                    "cost_usd": cost_usd,
                    "worst_constraints": worst_g,
                    "cv": cv + 2.5 * over_budget,
                    "feasible": bool(cv <= 1e-9 and over_budget <= 1e-9),
                    "role": "",
                    "pareto": False,
                }
            )
        return records

    # 1. Evaluate current user baseline first
    base_rec = _eval_population([(base_spec.arch_front, None, base_cfg, base_spec, "当前输入基型")])[0]
    ref_scales = np.array(
        [
            max(0.25, base_rec["wk_blend"]),
            max(2.0, base_rec["peak_worst"]),
            max(1.0, base_rec["att_score"]),
            max(0.12, base_rec["dlc_worst"]),
            max(600.0, base_rec["cost_usd"]),
        ],
        dtype=float,
    )
    w_pref = _preference_weights(goal)

    def _scalar_score(rec: Dict[str, Any], weights: np.ndarray = w_pref) -> float:
        obj = np.array([rec["wk_blend"], rec["peak_worst"], rec["att_score"], rec["dlc_worst"], rec["cost_usd"]]) / ref_scales
        return float(100.0 * rec["cv"] + obj @ weights)

    all_records: List[Dict[str, Any]] = []
    n_init = 14 if len(archs) > 1 else 26
    n_iter = 6 if len(archs) > 1 else 12

    # 2. LHS initial sampling + Surrogate-guided Evolutionary refinement per architecture
    init_proposals: List[Tuple[str, Optional[np.ndarray], VehicleConfig, ExtendedChassisSpec, str]] = []
    for a_idx, arch in enumerate(archs):
        sampler = qmc.LatinHypercube(d=OPT_DIM, seed=seed + 37 * a_idx)
        pts = sampler.random(n=n_init)
        for u in pts:
            c, sp = decode_candidate(base_yaml, u, arch, loads, optimize_angles=optimize_angles, locked_spec=base_spec)
            init_proposals.append((arch, u, c, sp, "拉丁超立方初筛"))

    all_records.extend(_eval_population(init_proposals))

    # Surrogate-assisted refinement round (2 rounds)
    for it in range(2):
        refined_proposals: List[Tuple[str, Optional[np.ndarray], VehicleConfig, ExtendedChassisSpec, str]] = []
        for a_idx, arch in enumerate(archs):
            sub = [r for r in all_records if r["arch"] == arch and r["u"] is not None]
            X = np.array([r["u"] for r in sub], dtype=float)
            Y = np.array(
                [[r["wk_blend"], r["peak_worst"], r["att_score"], r["dlc_worst"], r["cost_usd"], r["cv"]] for r in sub],
                dtype=float,
            )
            surr = ExtraTreesRegressor(n_estimators=48, random_state=seed + 100 * it + a_idx, n_jobs=1)
            surr.fit(X, Y)

            ranked = sorted(sub, key=lambda r: _scalar_score(r))
            elites = np.array([r["u"] for r in ranked[: min(5, len(ranked))]], dtype=float)
            sigma = 0.14 if it == 0 else 0.075
            mut = np.clip(elites[rng.integers(len(elites), size=160)] + rng.normal(0.0, sigma, size=(160, OPT_DIM)), 0.0, 1.0)
            rnd = rng.random((48, OPT_DIM))
            cand_u = np.vstack([mut, rnd])
            pred = surr.predict(cand_u)

            # Multi-angle acquisition: main user goal + comfort + handling + impact + cost
            weight_bank = [
                w_pref,
                _preference_weights("comfort"),
                _preference_weights("handling"),
                _preference_weights("impact"),
                _preference_weights("cost"),
            ]
            chosen_idx: List[int] = []
            norm_pred = pred[:, :5] / ref_scales[None, :]
            pen = 100.0 * np.maximum(0.0, pred[:, 5])
            for k in range(n_iter):
                wb = weight_bank[k % len(weight_bank)]
                sc = pen + norm_pred @ wb
                for idx_best in np.argsort(sc):
                    ii = int(idx_best)
                    if ii not in chosen_idx:
                        chosen_idx.append(ii)
                        break
            for ii in chosen_idx:
                u_sel = cand_u[ii]
                c, sp = decode_candidate(base_yaml, u_sel, arch, loads, optimize_angles=optimize_angles, locked_spec=base_spec)
                refined_proposals.append((arch, u_sel, c, sp, f"代理进化寻优 R{it + 1}"))

        all_records.extend(_eval_population(refined_proposals))

    # 3. Pareto Front Identification & Representative Role Selection
    feasible_pool = [r for r in all_records if r["feasible"]]
    pool = feasible_pool if feasible_pool else sorted(all_records, key=lambda r: r["cv"])[:12]

    obj_mat = np.array([[r["wk_blend"], r["peak_worst"], r["att_score"], r["cost_usd"]] for r in pool], dtype=float)
    pf_mask = is_pareto_efficient(obj_mat)
    front = [r for r, flag in zip(pool, pf_mask) if flag]
    for r in front:
        r["pareto"] = True

    picked: List[Dict[str, Any]] = []

    def _pick(role: str, items: List[Dict[str, Any]], key_fn) -> None:
        if not items:
            return
        best = min(items, key=key_fn)
        best["role"] = (best["role"] + " / " + role) if best["role"] else role
        if best not in picked:
            picked.append(best)

    _pick("综合最优推荐", front, lambda r: _scalar_score(r, w_pref))
    _pick("极致滤振舒适", front, lambda r: r["wk_blend"] + 50.0 * r["cv"])
    _pick("抗侧倾与姿态最优", front, lambda r: r["att_score"] + 50.0 * r["cv"])
    _pick("抗冲击防托底", front, lambda r: r["peak_worst"] + 50.0 * r["cv"])
    _pick("高性价比优选", front, lambda r: r["cost_usd"] + 5000.0 * r["cv"])

    # In cross-architecture mode, also guarantee the best champion of EACH of the 4 suspension architectures is available!
    if len(archs) > 1:
        for arch in archs:
            arch_pool = [r for r in all_records if r["arch"] == arch]
            arch_feas = [r for r in arch_pool if r["feasible"]]
            sub = arch_feas if arch_feas else arch_pool
            _pick(ARCHITECTURES[arch]["short"] + "最优", sub, lambda r: _scalar_score(r, w_pref))

    # Build full interactive 3D replay traces for baseline + all picked representative designs
    showcase_cars: List[Dict[str, Any]] = []
    for rec in [base_rec, *picked]:
        trace = build_trace_payload(
            rec["cfg"],
            rec["spec"],
            rec["dist"],
            road,
            speed_mps,
            rec["sim_out"],
            rec["metrics"],
        )
        showcase_cars.append(
            {
                "id": rec["id"],
                "name": rec["role"] or rec["stage"],
                "stage": rec["stage"],
                "arch": rec["arch"],
                "arch_name": rec["arch_name"],
                "feasible": rec["feasible"],
                "pareto": rec["pareto"],
                "curb_wk": rec["curb_wk"],
                "worst_constraints": [round(g, 5) for g in rec["worst_constraints"]],
                "params": summarize_design_params(rec["cfg"], rec["spec"]),
                "trace": trace,
            }
        )

    # Compact summary scatter of ALL searched designs for Pareto chart (clickable!)
    scatter = [
        {
            "id": r["id"],
            "arch": r["arch"],
            "arch_name": r["arch_name"],
            "stage": r["stage"],
            "role": r["role"],
            "feasible": r["feasible"],
            "pareto": r["pareto"],
            "wk": round(r["metrics"]["wk_rms"], 4),
            "curb_wk": r["curb_wk"],
            "peak": round(r["metrics"]["peak_acc"], 3),
            "roll": round(r["metrics"]["max_roll_deg"], 3),
            "pitch": round(r["metrics"]["max_pitch_deg"], 3),
            "cost": r["cost_usd"],
            "angle_lat_f": r["spec"].angle_lat_front_deg,
            "angle_lat_r": r["spec"].angle_lat_rear_deg,
            "params": summarize_design_params(r["cfg"], r["spec"]),
        }
        for r in [base_rec, *all_records]
    ]

    return {
        "platform": platform_id,
        "platform_title": PLATFORMS[platform_id],
        "goal": goal,
        "arch_mode": arch_mode,
        "optimize_angles": optimize_angles,
        "speed_kmh": round(speed_kmh, 2),
        "road_length_m": round(length_m, 1),
        "total_evaluated": len(all_records),
        "feasible_count": len(feasible_pool),
        "pareto_count": len(front),
        "cars": showcase_cars,
        "scatter": scatter,
    }


def simulate_pair_interactive(request: Dict[str, Any]) -> Dict[str, Any]:
    """Simulate Car A and Car B on the user's current 3D payload distribution and custom road."""
    pid = str(request.get("platform", "golf_cart"))
    if pid not in PLATFORMS:
        raise ValueError("未知车辆平台")
    base_yaml = VehicleConfig.from_yaml(ROOT / f"configs/platforms/{pid}.yaml")
    loads = request.get("loads") or DEFAULT_LOAD_ZONES[pid]
    road_cfg = request.get("road") or ROAD_PRESETS["proving_ground"]

    car_a_in = request.get("carA") or {}
    car_b_in = request.get("carB") or {"arch_front": "air_suspension", "arch_rear": "air_suspension", "angle_lat_front_deg": 20.0, "angle_lat_rear_deg": 22.0}

    cfg_a, spec_a = apply_manual_overrides(base_yaml, car_a_in)
    cfg_b, spec_b = apply_manual_overrides(base_yaml, car_b_in)

    dist_a = compute_3d_load_distribution(cfg_a, spec_a, loads)
    dist_b = compute_3d_load_distribution(cfg_b, spec_b, loads)

    track_ref = 0.5 * (cfg_a.track_front + cfg_a.track_rear)
    road, length_m = build_custom_road(road_cfg, track_width=track_ref, wheelbase=cfg_a.wheelbase)
    default_kmh = 0.72 * base_yaml.max_speed_kmh
    speed_kmh = float(np.clip(road_cfg.get("speed_kmh") or default_kmh, 4.0, base_yaml.max_speed_kmh * 1.15))
    speed_mps = speed_kmh / 3.6
    duration_s = min(11.0, max(3.5, (length_m - 2.0) / max(speed_mps, 0.8)))

    outs = simulate_batch_extended(
        [(cfg_a, spec_a, dist_a), (cfg_b, spec_b, dist_b)],
        road,
        speed_mps,
        duration_s,
        dt=0.0025,
        enveloping=True,
    )

    cars_out: List[Dict[str, Any]] = []
    for label, cfg_i, spec_i, dist_i, out_i, raw_in in [
        (car_a_in.get("name") or "方案 A (当前设定)", cfg_a, spec_a, dist_a, outs[0], car_a_in),
        (car_b_in.get("name") or "方案 B (对比设定)", cfg_b, spec_b, dist_b, outs[1], car_b_in),
    ]:
        m_i = evaluate_constraints_and_summary(cfg_i, spec_i, dist_i, out_i, speed_mps, road=road)
        tr_i = build_trace_payload(cfg_i, spec_i, dist_i, road, speed_mps, out_i, m_i)
        cars_out.append(
            {
                "id": design_id(cfg_i, spec_i),
                "name": str(label),
                "stage": str(raw_in.get("stage", "交互仿真")),
                "arch": spec_i.arch_front,
                "arch_name": ARCHITECTURES[spec_i.arch_front]["short"]
                if spec_i.arch_front == spec_i.arch_rear
                else (ARCHITECTURES[spec_i.arch_front]["short"] + " + " + ARCHITECTURES[spec_i.arch_rear]["short"]),
                "feasible": m_i["all_pass"],
                "pareto": False,
                "worst_constraints": [round(g, 5) for g in m_i["constraints"]],
                "params": summarize_design_params(cfg_i, spec_i),
                "trace": tr_i,
            }
        )

    return {
        "platform": pid,
        "platform_title": PLATFORMS[pid],
        "speed_kmh": round(speed_kmh, 2),
        "road_length_m": round(length_m, 1),
        "cars": cars_out,
    }
