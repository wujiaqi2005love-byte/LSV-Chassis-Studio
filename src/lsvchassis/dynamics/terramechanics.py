"""Tire-terrain interaction models for soft deformable ground (Bekker-Wong & Janosi-Hanamoto).

Implements:
  1. Rigid-wheel vs. flexible-tire critical ground pressure mode selection (Wong 2010, Ch. 2 & 4):
     Critical inflation+carcass pressure p_gc = p_infl + p_carcass.
     - Rigid mode (p_peak_rigid <= p_gc): parabolic/circular contact arc z(x) ~ z_0 - x^2 / D
       W = b * (k_c/b + k_phi) * sqrt(D * z_0) * z_0^n * (3 - n) / 3   (Bekker approximation)
     - Flexible mode (p_peak_rigid > p_gc): tire flattens over contact length l_c with mean ground
       pressure p_gc, plus curved entry zone up to sinkage z_f where Bekker p(z_f) = p_gc!
       This captures why lowering tire pressure from 1.5 bar to 0.5 bar drastically cuts sinkage
       and compaction resistance on beach sand.
  2. Compaction motion resistance R_c = b / (n + 1) * (k_c/b + k_phi) * z_0^(n + 1) + tire flexing loss.
  3. Janosi-Hanamoto shear stress tau(j) = (c + p * tan(phi_s)) * (1 - exp(-j / K_s)) integrated
     numerically over the wheel-soil interface to yield gross thrust H(slip), drawbar pull DP = H - R_c,
     driving torque M_w, and soft-soil lateral force F_y.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from lsvchassis.dynamics.parameters import SoilParams, TireParams


# Literature soil presets adapted from Wong (2010), Terramechanics and Off-Road Vehicle Engineering, 2nd ed.
SOIL_PRESETS: dict[str, SoilParams] = {
    "dry_sand": SoilParams(
        name="dry_sand",
        is_deformable=True,
        n=1.10,
        k_c_kpa=0.99,
        k_phi_kpa=1528.4,
        cohesion_kpa=1.04,
        friction_angle_deg=28.0,
        shear_deformation_m=0.025,
    ),
    "wet_beach_sand": SoilParams(
        name="wet_beach_sand",
        is_deformable=True,
        n=0.75,
        k_c_kpa=12.0,
        k_phi_kpa=2100.0,
        cohesion_kpa=3.50,
        friction_angle_deg=31.0,
        shear_deformation_m=0.018,
    ),
    "sandy_loam_turf": SoilParams(
        name="sandy_loam_turf",
        is_deformable=True,
        n=0.70,
        k_c_kpa=16.5,
        k_phi_kpa=1020.0,
        cohesion_kpa=4.80,
        friction_angle_deg=29.0,
        shear_deformation_m=0.020,
    ),
    "soft_clay_mud": SoilParams(
        name="soft_clay_mud",
        is_deformable=True,
        n=0.50,
        k_c_kpa=13.2,
        k_phi_kpa=692.2,
        cohesion_kpa=4.14,
        friction_angle_deg=13.0,
        shear_deformation_m=0.015,
    ),
}


@dataclass
class SoftSoilWheelResult:
    mode: str                       # 'rigid' or 'flexible'
    sinkage_m: float                # z_0 [m]
    contact_length_m: float         # projected contact length [m]
    compaction_resistance_n: float  # R_c [N]
    tire_flex_resistance_n: float   # R_flex [N]
    total_resistance_n: float       # R_tot = R_c + R_flex [N]
    gross_thrust_n: float           # H [N]
    drawbar_pull_n: float           # DP = H - R_tot [N]
    lateral_force_n: float          # F_y [N]
    drive_torque_nm: float          # wheel torque required [N*m]


def bekker_modulus_pa(width_m: float, soil: SoilParams) -> float:
    """Equivalent Bekker pressure-sinkage modulus k_eq = (k_c / b + k_phi) in Pa / m^n."""
    b = max(float(width_m), 0.04)
    return 1000.0 * (soil.k_c_kpa / b + soil.k_phi_kpa)


def solve_wheel_sinkage(
    fz: float,
    tire: TireParams,
    soil: SoilParams,
) -> tuple[str, float, float, float]:
    """Solve static/quasi-static wheel sinkage z_0 [m], contact length l_c [m], and tire deflection delta_t [m].

    Returns (mode, z_0, l_c, delta_t).
    """
    if fz <= 1e-3:
        return "rigid", 0.0, 0.0, 0.0

    D = 2.0 * tire.unloaded_radius
    b = tire.width
    n = soil.n
    k_eq = bekker_modulus_pa(b, soil)

    # Bekker rigid-wheel analytical relation: W = b * k_eq * sqrt(D) * ((3 - n)/3) * z_0^(n + 0.5)
    shape_coeff = max(0.35, (3.0 - min(n, 2.2)) / 3.0)
    z_rigid = (fz / (b * k_eq * math.sqrt(D) * shape_coeff)) ** (1.0 / (n + 0.5))
    z_rigid = min(z_rigid, 0.42 * D)
    p_peak_rigid = k_eq * (z_rigid ** n)

    # Critical tire ground pressure p_gc [Pa] (inflation + carcass stiffness pressure, Wong 2010)
    p_gc = tire.inflation_pressure_bar * 1e5 + tire.carcass_ground_pressure_kpa * 1e3

    if p_peak_rigid <= p_gc:
        l_c = math.sqrt(max(0.0, D * z_rigid - z_rigid ** 2))
        return "rigid", z_rigid, l_c, 0.0

    # Flexible tire mode: bottom of tire flattens at pressure p_gc; soil sinkage saturates at p(z_f) = p_gc
    z_flex = min((p_gc / k_eq) ** (1.0 / n), 0.40 * D)
    # Entry curved zone carries load W_entry = b * k_eq * sqrt(D) * shape_coeff * z_flex^(n + 0.5) * 0.5
    l_entry = math.sqrt(max(0.0, D * z_flex - z_flex ** 2))
    w_entry = 0.55 * b * p_gc * l_entry
    w_flat = max(0.0, fz - w_entry)
    l_flat = w_flat / (b * p_gc)
    l_total = l_entry + l_flat
    # Geometric chord deflection of flattened tire
    delta_t = min(0.30 * tire.unloaded_radius, (l_flat ** 2) / (4.0 * D) + fz / (3.0 * tire.k_vertical))
    return "flexible", z_flex, l_total, delta_t


def evaluate_soft_soil_wheel(
    fz: float,
    slip_ratio: float,
    slip_angle_rad: float,
    tire: TireParams,
    soil: SoilParams,
    n_quad: int = 32,
) -> SoftSoilWheelResult:
    """Compute soft-ground sinkage, motion resistance, tractive thrust, drawbar pull, and lateral force."""
    if fz <= 1e-3:
        return SoftSoilWheelResult("rigid", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    mode, z0, l_c, delta_t = solve_wheel_sinkage(fz, tire, soil)
    b = tire.width
    n = soil.n
    k_eq = bekker_modulus_pa(b, soil)

    # Soil compaction motion resistance R_c = b * integral_0^{z0} p(z) dz
    r_compaction = (b / (n + 1.0)) * k_eq * (z0 ** (n + 1.0))
    # Additional carcass hysteresis flexing resistance in flexible mode (Wong empirical formula)
    if mode == "flexible":
        r_flex = fz * (tire.rolling_resistance_c0 + 0.035 * (delta_t / max(tire.unloaded_radius, 0.1)))
    else:
        r_flex = 0.4 * fz * tire.rolling_resistance_c0
    r_tot = r_compaction + r_flex

    # Numerical integration of Janosi-Hanamoto shear stress along contact patch coordinate x in [0, l_c]
    # x = 0 at front entry of contact, x = l_c at rear exit
    c_pa = soil.cohesion_kpa * 1e3
    tan_phi = math.tan(math.radians(soil.friction_angle_deg))
    ks = max(soil.shear_deformation_m, 1e-4)

    xs = np.linspace(0.0, max(l_c, 1e-4), n_quad)
    # Normal pressure profile normalized so integral_0^{l_c} b * p(x) dx == F_z exactly
    if mode == "rigid":
        z_prof = z0 * (1.0 - ((l_c - xs) / max(l_c, 1e-5)) ** 2)
        p_raw = k_eq * np.power(np.maximum(z_prof, 0.0), n)
    else:
        # Trapezoidal entry ramp + flat constant-pressure plateau
        u = np.clip(xs / max(0.30 * l_c, 1e-5), 0.0, 1.0)
        p_raw = u
    area_force = float(np.trapezoid(b * p_raw, xs))
    p_prof = p_raw * (fz / max(area_force, 1e-6))

    # Longitudinal & lateral shear displacements accumulated from entry x=0 to x
    # Positive slip_ratio => traction; negative => braking
    j_x = slip_ratio * xs
    j_y = math.tan(max(-1.2, min(1.2, slip_angle_rad))) * xs
    j_mag = np.hypot(j_x, j_y)
    j_safe = np.maximum(j_mag, 1e-9)

    tau_max = c_pa + p_prof * tan_phi
    tau_mag = tau_max * (1.0 - np.exp(-j_mag / ks))

    tau_x = (j_x / j_safe) * tau_mag
    # Include passive sidewall bulldozing contribution in deep sinkage
    r_eff = max(0.08, tire.unloaded_radius - delta_t - 0.35 * z0)
    tau_y = (j_y / j_safe) * tau_mag

    gross_thrust = float(np.trapezoid(b * tau_x, xs))
    fy_shear = -float(np.trapezoid(b * tau_y, xs))
    # Lateral bulldozing passive earth resistance on sunken sidewall ~ 0.5 * K_p * c/gamma terms
    kp = (math.tan(math.radians(45.0 + 0.5 * soil.friction_angle_deg))) ** 2
    fy_bulldoze = -math.copysign(1.0, slip_angle_rad) * (
        1.5 * kp * c_pa * (z0 * max(l_c, 0.02)) * math.sin(min(abs(slip_angle_rad), 1.2))
    ) if abs(slip_angle_rad) > 1e-6 else 0.0

    fy = fy_shear + fy_bulldoze
    dp = gross_thrust - r_tot
    torque = abs(gross_thrust) * r_eff if slip_ratio >= 0 else -abs(gross_thrust) * r_eff
    return SoftSoilWheelResult(
        mode=mode,
        sinkage_m=z0,
        contact_length_m=l_c,
        compaction_resistance_n=r_compaction,
        tire_flex_resistance_n=r_flex,
        total_resistance_n=r_tot,
        gross_thrust_n=gross_thrust,
        drawbar_pull_n=dp,
        lateral_force_n=fy,
        drive_torque_nm=torque,
    )
