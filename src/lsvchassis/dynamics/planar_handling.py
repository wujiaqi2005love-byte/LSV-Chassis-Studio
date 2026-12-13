"""Model 6a: Linear 2-DOF Bicycle Handling Model (L0/L1) & 4-Wheel Planar Handling/Braking Model.

Conventions (ISO 8855):
  u = V_x : forward velocity (+x) [m/s]
  v = V_y : lateral velocity (+y, left) [m/s]
  r = dpsi/dt : yaw rate (+z, left turn) [rad/s]
  delta   : front road-wheel steer angle (+z, left steer) [rad]
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple
import math
import numpy as np

from lsvchassis.data.provenance import Provenance
from lsvchassis.dynamics.base import DynamicsModel, GRAVITY
from lsvchassis.dynamics.parameters import VehicleConfig
from lsvchassis.dynamics.roll_dynamics import RollPlaneModel
from lsvchassis.dynamics.terramechanics import evaluate_soft_soil_wheel
from lsvchassis.dynamics.tire import compute_wheel_slips, dugoff_forces, effective_mu_and_stiffness, magic_formula_forces


@dataclass
class BicycleHandlingSummary:
    c_alpha_front_n_per_rad: float
    c_alpha_rear_n_per_rad: float
    understeer_gradient_rad_per_mps2: float
    understeer_gradient_deg_per_g: float
    regime: str                           # 'understeer', 'neutral', or 'oversteer'
    characteristic_or_critical_speed_mps: float
    steady_state_yaw_gain_1_per_s: float  # (r / delta)_ss at reference speed
    steady_state_ay_gain_mps2_per_rad: float
    yaw_natural_freq_hz: float
    yaw_damping_ratio: float


class LinearBicycleModel(DynamicsModel):
    """Classical 2-DOF linear single-track lateral-yaw handling model at constant speed V_x."""

    model_name = "LinearBicycle_2DOF"
    provenance = Provenance.SIM_L1

    def __init__(
        self,
        cfg: VehicleConfig,
        load_fraction: float = 0.5,
        speed_mps: Optional[float] = None,
        steer_fn: Optional[Callable[[float], float]] = None,
    ) -> None:
        self.cfg = cfg
        self.props = cfg.with_load_fraction(load_fraction)
        self.vx = max(0.5, (0.75 * cfg.max_speed_kmh / 3.6) if speed_mps is None else float(speed_mps))
        self.steer_fn = steer_fn

        self.m = self.props["m_total"]
        self.I_zz = self.props["I_zz"]
        self.a = self.props["a_total"]
        self.b = self.props["b_total"]
        self.L = cfg.wheelbase

        # Per-axle cornering stiffness = 2 tires evaluated at static corner vertical load
        _, ca_f_1, _ = effective_mu_and_stiffness(np.array(0.5 * self.props["F_zf_static"]), cfg.front_tire)
        _, ca_r_1, _ = effective_mu_and_stiffness(np.array(0.5 * self.props["F_zr_static"]), cfg.rear_tire)
        self.Cf = 2.0 * float(ca_f_1)
        self.Cr = 2.0 * float(ca_r_1)

    @property
    def state_names(self) -> Tuple[str, ...]:
        return ("v_y", "r_yaw")

    def state_matrices(self) -> Tuple[np.ndarray, np.ndarray]:
        vx = self.vx
        m, iz, a, b, cf, cr = self.m, self.I_zz, self.a, self.b, self.Cf, self.Cr
        A = np.array(
            [
                [-(cf + cr) / (m * vx), -(a * cf - b * cr) / (m * vx) - vx],
                [-(a * cf - b * cr) / (iz * vx), -(a * a * cf + b * b * cr) / (iz * vx)],
            ],
            dtype=float,
        )
        B = np.array([cf / m, (a * cf) / iz], dtype=float)
        return A, B

    def analytical_summary(self) -> BicycleHandlingSummary:
        fzf = self.props["F_zf_static"]
        fzr = self.props["F_zr_static"]
        # K_us in rad / (m/s^2): delta = L/R + K_us * a_y  =>  K_us = (m_f / C_f) - (m_r / C_r)
        mf = fzf / GRAVITY
        mr = fzr / GRAVITY
        kus = (mf / self.Cf) - (mr / self.Cr)
        kus_deg_g = math.degrees(kus * GRAVITY)

        if kus > 1e-5:
            regime = "understeer"
            v_ref = math.sqrt(self.L / kus)
        elif kus < -1e-5:
            regime = "oversteer"
            v_ref = math.sqrt(self.L / (-kus))
        else:
            regime = "neutral"
            v_ref = float("inf")

        denom = self.L + kus * (self.vx ** 2)
        yaw_gain = (self.vx / denom) if denom > 1e-4 else float("inf")
        ay_gain = yaw_gain * self.vx

        A, _ = self.state_matrices()
        eigs = np.linalg.eigvals(A)
        wn = float(np.abs(eigs[0]))
        zeta = float(-np.real(eigs[0]) / max(wn, 1e-8))
        return BicycleHandlingSummary(
            c_alpha_front_n_per_rad=self.Cf,
            c_alpha_rear_n_per_rad=self.Cr,
            understeer_gradient_rad_per_mps2=kus,
            understeer_gradient_deg_per_g=kus_deg_g,
            regime=regime,
            characteristic_or_critical_speed_mps=v_ref,
            steady_state_yaw_gain_1_per_s=yaw_gain,
            steady_state_ay_gain_mps2_per_rad=ay_gain,
            yaw_natural_freq_hz=wn / (2.0 * math.pi),
            yaw_damping_ratio=zeta,
        )

    def rhs(self, t: float, x: np.ndarray) -> np.ndarray:
        A, B = self.state_matrices()
        delta = float(self.steer_fn(t)) if self.steer_fn is not None else 0.0
        return A @ x + B * delta

    def compute_outputs(self, t: np.ndarray, states: np.ndarray) -> Dict[str, np.ndarray]:
        vy, r = states[:, 0], states[:, 1]
        A, B = self.state_matrices()
        deltas = np.array([self.steer_fn(float(ti)) for ti in t]) if self.steer_fn is not None else np.zeros_like(t)
        xdot = states @ A.T + np.outer(deltas, B)
        ay = xdot[:, 0] + self.vx * r
        return {
            "delta_rad": deltas,
            "sideslip_deg": np.degrees(np.arctan2(vy, self.vx)),
            "yaw_rate_degps": np.degrees(r),
            "a_y": ay,
        }


def ackermann_wheel_steers(delta_center: float, wheelbase: float, track_front: float, ackermann_fraction: float = 0.75) -> Tuple[float, float]:
    """Compute (delta_FL, delta_FR) [rad] with fractional Ackermann steering geometry."""
    if abs(delta_center) < 1e-8:
        return 0.0, 0.0
    cot_c = 1.0 / math.tan(delta_center)
    shift = ackermann_fraction * (0.5 * track_front / max(wheelbase, 0.5))
    # For left turn delta_center > 0: FL is inside wheel (larger steer angle => smaller cotangent)
    delta_fl = math.atan2(1.0, cot_c - shift)
    delta_fr = math.atan2(1.0, cot_c + shift)
    if delta_center < 0.0:
        # atan2 with negative cot_c puts angle in (pi/2, pi); shift cleanly back to (-pi/2, 0)
        delta_fl -= math.pi
        delta_fr -= math.pi
    return delta_fl, delta_fr


def evaluate_axle_braking_balance(cfg: VehicleConfig, load_fraction: float = 0.5, mu_surface: float = 0.8) -> Dict[str, float]:
    """Analytical braking stability check: compare ideal front brake share vs installed brake_bias_front at a_x = -mu * g."""
    props = cfg.with_load_fraction(load_fraction)
    m = props["m_total"]
    L = cfg.wheelbase
    a = props["a_total"]
    b = props["b_total"]
    h = props["h_cg"]

    # At deceleration d_g = -a_x / g = mu_surface:
    # F_zf = m * g * (b + d_g * h) / L,  F_zr = m * g * (a - d_g * h) / L
    dg = mu_surface
    fzf = m * GRAVITY * (b + dg * h) / L
    fzr = max(0.0, m * GRAVITY * (a - dg * h) / L)
    ideal_front_share = fzf / (fzf + fzr)

    # Deceleration (in g) at which front vs rear locks first under installed brake_bias_front = beta:
    # Front locks when beta * m * g * d_f = mu * m * g * (b + d_f * h) / L  => d_f = mu * b / (beta * L - mu * h)
    # Rear  locks when (1-beta) * m * g * d_r = mu * m * g * (a - d_r * h) / L => d_r = mu * a / ((1 - beta) * L + mu * h)
    beta = cfg.brake_bias_front
    d_front_lock_g = (mu_surface * b) / max(beta * L - mu_surface * h, 1e-4)
    d_rear_lock_g = (mu_surface * a) / ((1.0 - beta) * L + mu_surface * h)
    front_locks_first = d_front_lock_g <= d_rear_lock_g + 1e-6

    return {
        "mu_surface": mu_surface,
        "installed_front_brake_bias": beta,
        "ideal_front_brake_bias_at_limit": ideal_front_share,
        "decel_front_lock_g": d_front_lock_g,
        "decel_rear_lock_g": d_rear_lock_g,
        "front_locks_first_stable": float(front_locks_first),
    }
