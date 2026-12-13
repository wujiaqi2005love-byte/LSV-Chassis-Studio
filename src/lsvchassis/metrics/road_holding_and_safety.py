"""Suspension working travel, dynamic tire load, wheel lift-off, steering, braking, and rollover metrics.

Covers Metrics 4, 5, 6, 7, 8, and 9 from Phase 3 specification.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from scipy.special import ndtr  # standard normal CDF Phi(z)

from lsvchassis.dynamics.base import GRAVITY
from lsvchassis.dynamics.parameters import VehicleConfig
from lsvchassis.dynamics.planar_handling import LinearBicycleModel, evaluate_axle_braking_balance
from lsvchassis.dynamics.roll_dynamics import RollPlaneModel


@dataclass
class TravelAndRoadHoldingMetrics:
    rms_jounce_mm: float                 # Metric 4a: max-corner RMS suspension travel on random road [mm]
    peak_jounce_obstacle_mm: float       # Metric 4b: max-corner peak jounce on design obstacle [mm]
    jounce_utilization_ratio: float      # Metric 4c: max(jounce / clear_jounce_limit) [-]
    min_jounce_margin_mm: float          # Metric 4d: min(clear_jounce_limit - peak_jounce) [mm]
    dynamic_load_coeff_max: float        # Metric 5:  max-corner sigma_{F_z} / F_{z,static} [-]
    gaussian_unload_prob: float          # Metric 6a: smooth analytical lift-off tail risk Phi(-1 / DLC) [-]
    liftoff_time_fraction_random: float  # Metric 6b: max-corner fraction of time with F_z == 0 on random road [-]
    max_contiguous_liftoff_ms: float     # Metric 6c: longest single wheel-airborne event across obstacle/road [ms]


@dataclass
class SteeringBrakingRolloverMetrics:
    understeer_gradient_deg_per_g: float  # Metric 7a: linear K_us [deg/g]
    understeer_target_penalty: float      # Metric 7b: deviation outside target [K_min, K_max] (asymmetric for oversteer)
    yaw_rise_time_90_s: float             # Metric 7c: 90% step/ramp-steer yaw rate response time [s]
    yaw_overshoot_pct: float              # Metric 7d: transient yaw rate overshoot [%]
    yaw_damping_ratio: float              # Metric 7e: linear yaw mode damping ratio [-]
    brake_lock_margin_low_mu_g: float     # Metric 8a: d_rear_lock - d_front_lock at mu = 0.30 [g] (>=0 => stable)
    brake_lock_margin_high_mu_g: float    # Metric 8b: d_rear_lock - d_front_lock at mu = 0.80 [g] (>=0 => stable)
    braking_efficiency_high_mu: float     # Metric 8c: min(d_front, d_rear) / mu [-]
    peak_braking_pitch_deg: float         # Metric 8d: peak pitch dive during 0.5g/limit braking [deg]
    ssf_static: float                     # Metric 9a: Static Stability Factor T_eff / (2 * h_cg) [-]
    quasi_static_rollover_g: float        # Metric 9b: compliance-degraded rollover lateral accel [g]
    roll_gradient_deg_per_g: float        # Metric 3c/9c: steady-state roll gradient [deg/g]
    peak_dynamic_ltr: float               # Metric 9d: peak |LTR| during max-speed J-turn [-]
    peak_dynamic_roll_deg: float          # Metric 3d/9e: peak dynamic roll angle during J-turn [deg]


def max_contiguous_duration_ms(binary_flag: np.ndarray, dt: float) -> float:
    """Compute maximum contiguous duration [ms] where binary_flag > 0.5 across 1D or 2D (N_t, N_corners) array."""
    arr = np.asarray(binary_flag) > 0.5
    if arr.ndim == 1:
        arr = arr[:, None]
    best_steps = 0
    for col in range(arr.shape[1]):
        x = arr[:, col].astype(np.int8)
        if not np.any(x):
            continue
        padded = np.concatenate(([0], x, [0]))
        diffs = np.diff(padded)
        starts = np.where(diffs == 1)[0]
        ends = np.where(diffs == -1)[0]
        best_steps = max(best_steps, int(np.max(ends - starts)))
    return 1000.0 * best_steps * float(dt)


def evaluate_travel_and_road_holding(
    t_rand: np.ndarray,
    jounces_rand: np.ndarray,       # (N_t, 4) [m]
    fz_rand: np.ndarray,            # (N_t, 4) [N]
    t_obs: np.ndarray,
    jounces_obs: np.ndarray,        # (N_t_obs, 4) [m]
    fz_obs: np.ndarray,             # (N_t_obs, 4) [N]
    fz_static_4corner: np.ndarray,  # (4,) [N]
    jounce_limits_4corner: np.ndarray,  # (4,) [m]
    warmup_s: float = 1.0,
) -> TravelAndRoadHoldingMetrics:
    """Compute Metrics 4, 5, and 6 from random-road and discrete-obstacle trajectories."""
    mask = t_rand >= warmup_s if t_rand[-1] > warmup_s + 0.5 else np.ones_like(t_rand, dtype=bool)
    jr = jounces_rand[mask]
    fzr = fz_rand[mask]

    rms_j_corners = np.sqrt(np.mean(jr ** 2, axis=0))
    rms_j_mm = 1000.0 * float(np.max(rms_j_corners))

    peak_j_corners = np.maximum(np.max(jr, axis=0), np.max(jounces_obs, axis=0))
    peak_j_obs_mm = 1000.0 * float(np.max(jounces_obs))
    util_ratio = float(np.max(peak_j_corners / np.maximum(jounce_limits_4corner, 1e-4)))
    min_margin_mm = 1000.0 * float(np.min(jounce_limits_4corner - peak_j_corners))

    sigma_fz = np.std(fzr, axis=0)
    dlcs = sigma_fz / np.maximum(fz_static_4corner, 1.0)
    dlc_max = float(np.max(dlcs))
    unload_prob = float(ndtr(-1.0 / max(dlc_max, 1e-6)))

    liftoff_rand = (fzr <= 1e-6).astype(float)
    liftoff_obs = (fz_obs <= 1e-6).astype(float)
    frac_rand = float(np.max(np.mean(liftoff_rand, axis=0)))

    dt_r = float(t_rand[1] - t_rand[0])
    dt_o = float(t_obs[1] - t_obs[0])
    max_ms = max(
        max_contiguous_duration_ms(liftoff_rand, dt_r),
        max_contiguous_duration_ms(liftoff_obs, dt_o),
    )

    return TravelAndRoadHoldingMetrics(
        rms_jounce_mm=rms_j_mm,
        peak_jounce_obstacle_mm=peak_j_obs_mm,
        jounce_utilization_ratio=util_ratio,
        min_jounce_margin_mm=min_margin_mm,
        dynamic_load_coeff_max=dlc_max,
        gaussian_unload_prob=unload_prob,
        liftoff_time_fraction_random=frac_rand,
        max_contiguous_liftoff_ms=max_ms,
    )


def evaluate_handling_braking_rollover(
    cfg: VehicleConfig,
    load_fraction: float,
    kus_target_band_deg_per_g: tuple[float, float] = (0.3, 3.5),
    jturn_t: np.ndarray | None = None,
    jturn_yaw_rate_degps: np.ndarray | None = None,
    jturn_roll_deg: np.ndarray | None = None,
    jturn_abs_ltr: np.ndarray | None = None,
    steer_start_s: float = 0.5,
) -> SteeringBrakingRolloverMetrics:
    """Compute Metrics 7, 8, and 9 combining analytical stability indices with optional L2 J-turn trajectory."""
    v_ref = 0.75 * cfg.max_speed_kmh / 3.6
    bc = LinearBicycleModel(cfg, load_fraction=load_fraction, speed_mps=v_ref)
    bs = bc.analytical_summary()
    rp = RollPlaneModel(cfg, load_fraction=load_fraction, nonlinear=False).analytical_summary()

    # Account for elastic lateral load-transfer understeer contribution from front vs rear roll stiffness share!
    # By tire load sensitivity, increasing front roll stiffness share shifts lateral load transfer forward,
    # adding understeer delta_K_us ~ 2 * k_mu * (lambda_f / C_f_norm - (1 - lambda_f) / C_r_norm)
    props = cfg.with_load_fraction(load_fraction)
    lam_f = rp.front_roll_stiffness_share
    wf_share = props["b_total"] / cfg.wheelbase
    # Roll-balance understeer increment when front roll stiffness share exceeds front static weight share
    kus_roll_deg_g = 2.8 * (
        cfg.front_tire.load_sensitivity * (lam_f - wf_share) * (GRAVITY / max(cfg.front_tire.cornering_stiffness_norm, 2.0)) * (180.0 / math.pi)
    )
    kus_eff = bs.understeer_gradient_deg_per_g + kus_roll_deg_g

    k_min, k_max = kus_target_band_deg_per_g
    if kus_eff < k_min:
        # Penalize static oversteer (kus_eff < 0) more strongly than mild low-understeer
        oversteer_weight = 2.5 if kus_eff < 0.0 else 1.0
        kus_pen = oversteer_weight * (k_min - kus_eff)
    elif kus_eff > k_max:
        kus_pen = kus_eff - k_max
    else:
        kus_pen = 0.0

    # Braking lock margins at low mu (0.30) and high mu (0.80)
    brk_lo = evaluate_axle_braking_balance(cfg, load_fraction=load_fraction, mu_surface=0.30)
    brk_hi = evaluate_axle_braking_balance(cfg, load_fraction=load_fraction, mu_surface=0.80)
    margin_lo = brk_lo["decel_rear_lock_g"] - brk_lo["decel_front_lock_g"]
    margin_hi = brk_hi["decel_rear_lock_g"] - brk_hi["decel_front_lock_g"]
    eff_hi = min(brk_hi["decel_front_lock_g"], brk_hi["decel_rear_lock_g"]) / 0.80

    # Quasi-static braking pitch dive angle at 0.6g (or max achievable mu=0.8 decel)
    from lsvchassis.dynamics.suspension import corner_wheel_rate_linear
    kw_f, _ = corner_wheel_rate_linear(cfg.front_suspension)
    kw_r, _ = corner_wheel_rate_linear(cfg.rear_suspension)
    k_pitch = 2.0 * kw_f * (props["a"] ** 2) + 2.0 * kw_r * (props["b"] ** 2)
    h_pitch = max(0.05, props["h_sprung"] - 0.5 * (cfg.front_suspension.roll_center_height + cfg.rear_suspension.roll_center_height))
    decel_eval = min(0.65, min(brk_hi["decel_front_lock_g"], brk_hi["decel_rear_lock_g"])) * GRAVITY
    pitch_dive_deg = math.degrees((props["m_sprung"] * decel_eval * h_pitch) / max(k_pitch, 100.0))

    if jturn_t is not None and jturn_yaw_rate_degps is not None and jturn_roll_deg is not None and jturn_abs_ltr is not None:
        r_ss = float(np.mean(np.abs(jturn_yaw_rate_degps[-max(5, len(jturn_t) // 8):])))
        r_abs = np.abs(jturn_yaw_rate_degps)
        r_peak = float(np.max(r_abs))
        overshoot = 100.0 * max(0.0, (r_peak - r_ss) / max(r_ss, 1e-3))

        idx_90 = np.where(r_abs >= 0.90 * r_ss)[0]
        t_rise = float(max(0.02, jturn_t[idx_90[0]] - steer_start_s)) if len(idx_90) > 0 else float(jturn_t[-1] - steer_start_s)
        peak_ltr = float(np.max(jturn_abs_ltr))
        peak_roll = float(np.max(np.abs(jturn_roll_deg)))
    else:
        # Fast L1 linear step-steer analytical estimate
        wn_yaw = max(2.0 * math.pi * bs.yaw_natural_freq_hz, 0.5)
        zeta = np.clip(bs.yaw_damping_ratio, 0.05, 2.0)
        t_rise = float((1.0 + 1.1 * zeta + 1.4 * (zeta ** 2)) / wn_yaw)
        overshoot = float(100.0 * math.exp(-math.pi * zeta / math.sqrt(1.0 - min(zeta, 0.999) ** 2))) if zeta < 1.0 else 0.0
        # Estimate peak J-turn lateral accel at 10 deg steer & 0.85 * V_max
        v_jt = min(7.5, 0.85 * cfg.max_speed_kmh / 3.6)
        delta_jt = math.radians(10.0)
        ay_est_g = min(0.75, (v_jt ** 2) * delta_jt / max(cfg.wheelbase + (kus_eff * math.pi / 180.0 / GRAVITY) * (v_jt ** 2) * GRAVITY, 0.5) / GRAVITY)
        dyn_amp = 1.0 + 0.22 * math.exp(-1.8 * rp.roll_natural_freq_hz * 0.25)
        peak_ltr = float(min(1.0, dyn_amp * ay_est_g / max(rp.quasi_static_rollover_ay_g, 0.15)))
        peak_roll = float(dyn_amp * ay_est_g * rp.roll_gradient_deg_per_g)

    return SteeringBrakingRolloverMetrics(
        understeer_gradient_deg_per_g=kus_eff,
        understeer_target_penalty=kus_pen,
        yaw_rise_time_90_s=t_rise,
        yaw_overshoot_pct=overshoot,
        yaw_damping_ratio=bs.yaw_damping_ratio,
        brake_lock_margin_low_mu_g=margin_lo,
        brake_lock_margin_high_mu_g=margin_hi,
        braking_efficiency_high_mu=eff_hi,
        peak_braking_pitch_deg=pitch_dive_deg,
        ssf_static=rp.ssf_mean,
        quasi_static_rollover_g=rp.quasi_static_rollover_ay_g,
        roll_gradient_deg_per_g=rp.roll_gradient_deg_per_g,
        peak_dynamic_ltr=peak_ltr,
        peak_dynamic_roll_deg=peak_roll,
    )
