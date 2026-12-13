"""Nonlinear suspension kinematics, spring/bump-stop/leaf-friction, and asymmetric digressive dampers.

Sign convention:
  Wheel jounce deflection j = z_u - z_{s,corner}  [m]
    j > 0 : suspension compression (wheel moves up relative to body corner; upward force on body > 0)
    j < 0 : suspension rebound / extension
  Jounce velocity v_j = dz_u/dt - dz_{s,corner}/dt  [m/s]
"""
from __future__ import annotations

import math
import numpy as np

from lsvchassis.dynamics.parameters import AxleSuspensionParams, DamperParams, SpringParams


def spring_component_force(
    delta_s: float | np.ndarray,
    vel_s: float | np.ndarray,
    params: SpringParams,
    jounce_limit_s: float | None = None,
    rebound_limit_s: float | None = None,
) -> np.ndarray:
    """Force along spring axis [N] as a function of dynamic spring compression delta_s [m] and speed vel_s [m/s].

    Note: static equilibrium force m_corner * g is handled separately (or via total deflection delta_st + delta_s).
    Here delta_s is the *deviation* from static ride height unless preload_deflection is evaluated explicitly;
    preload shifts static ride height while progressive / bump-stop terms depend on stroke relative to travel limits.
    """
    d = np.asarray(delta_s, dtype=float)
    v = np.asarray(vel_s, dtype=float)

    # Primary linear + cubic progressive stiffness
    f = params.k_linear * d + params.k_progressive * (d ** 3)

    # Dual-rate helper spring engagement in compression
    if params.k_helper > 0.0:
        over_h = np.maximum(0.0, d - params.helper_gap)
        f = f + params.k_helper * over_h

    # Elastomeric bump stop (compression) and rebound stop (extension)
    j_lim = params.jounce_travel if jounce_limit_s is None else jounce_limit_s
    r_lim = params.rebound_travel if rebound_limit_s is None else rebound_limit_s

    over_jounce = np.maximum(0.0, d - j_lim)
    over_rebound = np.maximum(0.0, -d - r_lim)
    f = f + params.bump_stop_k * np.power(over_jounce, params.bump_stop_exp)
    f = f - params.bump_stop_k * np.power(over_rebound, params.bump_stop_exp)

    # Smooth inter-leaf dry friction (hysteresis loop under cyclic loading)
    if params.leaf_friction_force > 0.0:
        f = f + params.leaf_friction_force * np.tanh(v / max(params.friction_vel_scale, 1e-5))

    return f


def damper_component_force(
    vel_d: float | np.ndarray,
    params: DamperParams,
) -> np.ndarray:
    """Asymmetric digressive damper shaft force [N] (positive in compression vel_d > 0, negative in rebound vel_d < 0).

    Uses a C^1 smooth knee transition between low-speed bleed/shim slope c_ls and high-speed blow-off slope c_hs = r * c_ls:
      For u = |v| >= 0:
        f_mag(u) = c_hs * u + (c_ls - c_hs) * (v_k * tanh_like or softplus knee)
      Specifically, with softplus S(x) = s * log(1 + exp(x/s)):
        min_smooth(u, v_k) = u - S(u - v_k) + S(-v_k)
        f_mag(u) = c_ls * min_smooth(u, v_k) + c_hs * (u - min_smooth(u, v_k))
      which satisfies f_mag(0) = 0, df/du(0+) = c_ls, and df/du(u >> v_k) = c_hs!
    """
    v = np.asarray(vel_d, dtype=float)
    s = max(float(params.smooth_transition), 1e-5)

    def _branch(u: np.ndarray, c_ls: float, vk: float, ratio: float) -> np.ndarray:
        c_hs = c_ls * ratio
        # Numerically stable softplus s * logaddexp(0, x/s)
        sp_u = s * np.logaddexp(0.0, (u - vk) / s)
        sp_0 = s * np.logaddexp(0.0, -vk / s)
        u_low = u - sp_u + sp_0
        u_high = np.maximum(0.0, u - u_low)
        return c_ls * u_low + c_hs * u_high

    u_pos = np.maximum(0.0, v)
    u_neg = np.maximum(0.0, -v)
    f_comp = _branch(u_pos, params.c_comp_ls, params.v_knee_comp, params.hs_ratio_comp)
    f_reb = _branch(u_neg, params.c_reb_ls, params.v_knee_reb, params.hs_ratio_reb)
    return np.where(v >= 0.0, f_comp, -f_reb)


def corner_wheel_rate_linear(axle: AxleSuspensionParams) -> tuple[float, float]:
    """Equivalent linearized wheel rate K_w [N/m] and wheel damping C_w [N*s/m] around static equilibrium.

    For asymmetric dampers, the energy-equivalent linear damping coefficient over harmonic motion
    is the average of low-speed compression and rebound coefficients: c_eq = 0.5 * (c_comp_ls + c_reb_ls).
    """
    mr = axle.effective_mr
    kw = axle.spring.k_linear * (mr ** 2)
    c_eq = 0.5 * (axle.damper.c_comp_ls + axle.damper.c_reb_ls)
    cw = c_eq * (mr ** 2)
    return kw, cw


def corner_suspension_wheel_force(
    jounce_wheel: float | np.ndarray,
    jounce_vel_wheel: float | np.ndarray,
    axle: AxleSuspensionParams,
) -> np.ndarray:
    """Nonlinear vertical suspension force at the wheel plane [N] (deviation from static preload equilibrium).

    Includes progressive linkage motion ratio MR(j) = (MR_0 + mr_prog * j) * cos(theta_d):
      delta_s = integral_0^j MR(u) du = cos(theta_d) * (MR_0 * j + 0.5 * mr_prog * j^2)
      vel_s   = MR(j) * v_j
      F_wheel = MR(j) * (F_spring(delta_s, vel_s) + F_damper(vel_s))
    Virtual work conservation: F_wheel * dj = (F_spring + F_damper) * d(delta_s).
    """
    j = np.asarray(jounce_wheel, dtype=float)
    vj = np.asarray(jounce_vel_wheel, dtype=float)
    cos_th = math.cos(math.radians(axle.damper_angle_deg))

    mr_inst = np.maximum(0.15, (axle.motion_ratio + axle.mr_progressive * j) * cos_th)
    delta_s = cos_th * (axle.motion_ratio * j + 0.5 * axle.mr_progressive * (j ** 2))
    vel_s = mr_inst * vj

    # Map wheel travel envelope to spring stroke envelope via nominal effective MR
    mr0 = max(axle.effective_mr, 0.15)
    f_sp = spring_component_force(
        delta_s,
        vel_s,
        axle.spring,
        jounce_limit_s=axle.spring.jounce_travel * mr0,
        rebound_limit_s=axle.spring.rebound_travel * mr0,
    )
    f_da = damper_component_force(vel_s, axle.damper)
    return mr_inst * (f_sp + f_da)
