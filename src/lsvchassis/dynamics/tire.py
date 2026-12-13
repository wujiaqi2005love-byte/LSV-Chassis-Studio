"""Nonlinear tire models: vertical unilateral contact + Pacejka Magic Formula + Dugoff brush model.

Conventions (ISO 8855):
  F_z >= 0 : normal load upward on tire from ground [N]
  kappa    : longitudinal slip ratio [-], positive in traction (R_e * omega > V_x), negative in braking
  alpha    : slip angle [rad], alpha = atan2(V_sy, |V_x|), so positive V_sy (sliding left) yields F_y < 0 (restoring right)
"""
from __future__ import annotations

import numpy as np

from lsvchassis.dynamics.parameters import TireParams


def tire_vertical_force(
    deflection: float | np.ndarray,
    deflection_vel: float | np.ndarray,
    tire: TireParams,
    allow_liftoff: bool = True,
    smooth_liftoff_n: float = 0.0,
) -> np.ndarray:
    """Compute normal tire ground contact force F_z [N] from compression deflection = z_road - z_u + delta_static.

    When allow_liftoff is True, tension forces are disallowed (F_z >= 0).
    If smooth_liftoff_n > 0, uses softplus smoothing for gradient-based solvers.
    """
    d = np.asarray(deflection, dtype=float)
    dv = np.asarray(deflection_vel, dtype=float)
    kt = tire.k_vertical

    if not allow_liftoff:
        return kt * d + tire.c_vertical * dv

    # Damping only acts while tire is in contact (d > 0) and cannot pull tire into ground
    in_contact = d > 0.0
    f_raw = np.where(in_contact, kt * d + tire.c_vertical * dv, 0.0)
    if smooth_liftoff_n > 0.0:
        s = float(smooth_liftoff_n)
        return s * np.logaddexp(0.0, (kt * d + tire.c_vertical * dv) / s)
    return np.maximum(0.0, f_raw)


def effective_mu_and_stiffness(fz: np.ndarray, tire: TireParams, surface_mu_scale: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load-sensitive peak friction coefficient mu(F_z), cornering stiffness C_alpha(F_z), and slip stiffness C_kappa(F_z)."""
    fz_pos = np.maximum(fz, 0.0)
    fz0 = max(tire.nominal_load, 100.0)
    dfz = (fz_pos - fz0) / fz0

    # Degressive friction coefficient with load sensitivity, clamped safely
    mu = surface_mu_scale * tire.mu_peak * np.clip(1.0 - tire.load_sensitivity * dfz, 0.45, 1.30)

    # Pacejka sinusoidal load-saturation law for cornering stiffness: peaks around ~1.8 * F_z0
    c_alpha_peak = tire.cornering_stiffness_norm * fz0 * 1.15
    c_alpha = c_alpha_peak * np.sin(2.0 * np.arctan(fz_pos / (1.8 * fz0))) / np.sin(2.0 * np.arctan(1.0 / 1.8))

    # Longitudinal slip stiffness nearly proportional to F_z with mild degressivity
    c_kappa = tire.long_stiffness_norm * fz_pos * np.clip(1.0 - 0.08 * dfz, 0.6, 1.2)
    return mu, np.maximum(c_alpha, 1e-6), np.maximum(c_kappa, 1e-6)


def _magic_formula_1d(x: np.ndarray, B: np.ndarray, C: float, D: np.ndarray, E: float) -> np.ndarray:
    bx = B * x
    return D * np.sin(C * np.arctan(bx - E * (bx - np.arctan(bx))))


def magic_formula_forces(
    kappa: float | np.ndarray,
    alpha_rad: float | np.ndarray,
    fz: float | np.ndarray,
    tire: TireParams,
    surface_mu_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Combined-slip empirical Pacejka Magic Formula planar forces (F_x, F_y) [N].

    Pure-slip curves satisfy exact initial slopes dF_x/dkappa(0) = B_x C_x D_x = C_kappa(F_z)
    and dF_y/dalpha(0) = -B_y C_y D_y = -C_alpha(F_z).
    Combined slip uses normalized theoretical slip vector (Pacejka similarity / friction-ellipse coupling).
    """
    kap = np.asarray(kappa, dtype=float)
    alp = np.asarray(alpha_rad, dtype=float)
    fz_arr = np.maximum(np.asarray(fz, dtype=float), 0.0)

    mu, c_alpha, c_kappa = effective_mu_and_stiffness(fz_arr, tire, surface_mu_scale=surface_mu_scale)
    D = np.maximum(mu * fz_arr, 1e-8)

    # Normalized directional slips so combined slip naturally obeys the friction circle/ellipse
    sigma_x = (c_kappa * kap) / D
    sigma_y = (c_alpha * np.tan(np.clip(alp, -1.35, 1.35))) / D
    sigma_tot = np.hypot(sigma_x, sigma_y)
    sigma_safe = np.maximum(sigma_tot, 1e-9)

    # Pure equivalent arguments evaluated at total normalized slip magnitude
    # Because x_norm = C_stiff * slip / D, stiffness wrt x_norm at origin is 1.0 => B_norm = 1 / C_shape
    fx_mag = _magic_formula_1d(sigma_tot, np.full_like(D, 1.0 / tire.mf_C_long), tire.mf_C_long, D, tire.mf_E_long)
    fy_mag = _magic_formula_1d(sigma_tot, np.full_like(D, 1.0 / tire.mf_C_lat), tire.mf_C_lat, D, tire.mf_E_lat)

    fx = np.where(fz_arr > 0.0, (sigma_x / sigma_safe) * fx_mag, 0.0)
    fy = np.where(fz_arr > 0.0, -(sigma_y / sigma_safe) * fy_mag, 0.0)
    return fx, fy


def dugoff_forces(
    kappa: float | np.ndarray,
    alpha_rad: float | np.ndarray,
    fz: float | np.ndarray,
    tire: TireParams,
    surface_mu_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Analytical Dugoff-Fancher-Segel (1970) combined-slip brush tire model (F_x, F_y) [N].

    Valuable for LSVs when full Magic Formula bench parameters are unavailable: requires only
    vertical load, peak friction mu, cornering stiffness C_alpha, and longitudinal stiffness C_kappa.
    """
    kap = np.clip(np.asarray(kappa, dtype=float), -0.98, 5.0)
    alp = np.clip(np.asarray(alpha_rad, dtype=float), -1.35, 1.35)
    fz_arr = np.maximum(np.asarray(fz, dtype=float), 0.0)

    mu, c_alpha, c_kappa = effective_mu_and_stiffness(fz_arr, tire, surface_mu_scale=surface_mu_scale)
    denom = np.maximum(1.0 - np.minimum(kap, 0.0), 0.05)  # standard Dugoff denominator 1 + |slip| stability

    tan_a = np.tan(alp)
    fx_lin = c_kappa * kap / denom
    fy_lin = -c_alpha * tan_a / denom

    force_demand = 2.0 * np.hypot(fx_lin, fy_lin)
    lam = (mu * fz_arr) / np.maximum(force_demand, 1e-9)
    f_lam = np.where(lam < 1.0, (2.0 - lam) * lam, 1.0)

    fx = np.where(fz_arr > 0.0, fx_lin * f_lam, 0.0)
    fy = np.where(fz_arr > 0.0, fy_lin * f_lam, 0.0)
    return fx, fy


def compute_wheel_slips(
    vx_wheel: float | np.ndarray,
    vy_wheel: float | np.ndarray,
    omega: float | np.ndarray,
    r_eff: float | np.ndarray,
    v_min: float = 0.35,
) -> tuple[np.ndarray, np.ndarray]:
    """Regularized longitudinal slip ratio kappa [-] and lateral slip angle alpha [rad] valid at low speeds."""
    vx = np.asarray(vx_wheel, dtype=float)
    vy = np.asarray(vy_wheel, dtype=float)
    om = np.asarray(omega, dtype=float)
    r = np.asarray(r_eff, dtype=float)

    v_ref = np.maximum(np.maximum(np.abs(vx), np.abs(om * r)), v_min)
    kappa = (om * r - vx) / v_ref
    alpha = np.arctan2(vy, np.maximum(np.abs(vx), v_min))
    return kappa, alpha
