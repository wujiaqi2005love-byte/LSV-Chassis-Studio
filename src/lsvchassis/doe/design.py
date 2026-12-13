"""Shared normalized Phase 3–4 design space."""
import copy
import numpy as np
from lsvchassis.dynamics import VehicleConfig

FACTORS = ("spring_f", "spring_r", "damping_f", "damping_r", "arb_f", "arb_r",
           "track", "jounce", "pressure_f", "pressure_r", "preload", "brake_bias")


def perturb_config(base: VehicleConfig, u: np.ndarray) -> VehicleConfig:
    """Map 12D unit cube vector u in [0, 1]^12 into physically scaled chassis design variations around `base`."""
    u = np.asarray(u, dtype=float)
    if u.shape != (len(FACTORS),) or not np.all((u >= 0) & (u <= 1)):
        raise ValueError("Expected 12 normalized coordinates in [0,1]")
    cfg = copy.deepcopy(base)
    # u0, u1: front & rear spring stiffness multipliers [0.70, 1.65]
    cfg.front_suspension.spring.k_linear = base.front_suspension.spring.k_linear * (0.70 + 0.95 * u[0])
    cfg.rear_suspension.spring.k_linear = base.rear_suspension.spring.k_linear * (0.70 + 0.95 * u[1])
    # u2, u3: front & rear damping multipliers [0.60, 1.90]
    sf_d = 0.60 + 1.30 * u[2]
    sr_d = 0.60 + 1.30 * u[3]
    cfg.front_suspension.damper.c_comp_ls = base.front_suspension.damper.c_comp_ls * sf_d
    cfg.front_suspension.damper.c_reb_ls = base.front_suspension.damper.c_reb_ls * sf_d
    cfg.rear_suspension.damper.c_comp_ls = base.rear_suspension.damper.c_comp_ls * sr_d
    cfg.rear_suspension.damper.c_reb_ls = base.rear_suspension.damper.c_reb_ls * sr_d
    # u4, u5: front & rear anti-roll bar stiffness
    cfg.front_suspension.anti_roll_bar_k = 14000.0 * (u[4] ** 1.3)
    cfg.rear_suspension.anti_roll_bar_k = 8000.0 * (u[5] ** 1.5)
    # u6: track width multiplier [0.95, 1.15]
    t_mult = 0.95 + 0.20 * u[6]
    cfg.track_front = base.track_front * t_mult
    cfg.track_rear = base.track_rear * t_mult
    if cfg.front_suspension.topology == "independent":
        cfg.front_suspension.spring_track = cfg.track_front
    if cfg.rear_suspension.topology == "independent":
        cfg.rear_suspension.spring_track = cfg.track_rear
    else:
        cfg.rear_suspension.spring_track = base.rear_suspension.spring_track * t_mult
    # u7: suspension jounce travel multiplier [0.90, 1.40]
    j_mult = 0.90 + 0.50 * u[7]
    cfg.front_suspension.spring.jounce_travel = base.front_suspension.spring.jounce_travel * j_mult
    cfg.rear_suspension.spring.jounce_travel = base.rear_suspension.spring.jounce_travel * j_mult
    # u8, u9: front & rear tire inflation pressure multipliers [0.75, 1.35]
    cfg.front_tire.inflation_pressure_bar = base.front_tire.inflation_pressure_bar * (0.75 + 0.60 * u[8])
    cfg.rear_tire.inflation_pressure_bar = base.rear_tire.inflation_pressure_bar * (0.75 + 0.60 * u[9])
    # u10: spring preload deflection [0.005, 0.055] m (controls laden ground-clearance sag!)
    preload = 0.005 + 0.050 * u[10]
    cfg.front_suspension.spring.preload_deflection = preload
    cfg.rear_suspension.spring.preload_deflection = preload * 1.25
    # u11: front hydraulic brake proportioning bias [0.68, 0.80] (satisfies short-wheelbase high-CG front-first lock!)
    cfg.brake_bias_front = 0.68 + 0.12 * u[11]
    return cfg
