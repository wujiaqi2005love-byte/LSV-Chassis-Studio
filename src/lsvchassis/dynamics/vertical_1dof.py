"""Model 1: Single-Degree-of-Freedom (1-DOF) Base-Excited Spring-Damper Sprung-Mass Model.

Governing equation (linear):
  m_s * ddot(z_s) + c_eq * (dot(z_s) - dot(z_r)) + k_eq * (z_s - z_r) = 0

Provides:
  - L0 analytical natural frequency, damping ratio, transmissibility |H(i*omega)|, and step/free-decay response
  - L2 nonlinear time-domain ODE supporting asymmetric digressive damping, progressive spring, and bump stops
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple
import math
import numpy as np

from lsvchassis.data.provenance import Provenance
from lsvchassis.dynamics.base import DynamicsModel
from lsvchassis.dynamics.parameters import AxleSuspensionParams
from lsvchassis.dynamics.road import RoadProfile
from lsvchassis.dynamics.suspension import corner_suspension_wheel_force, corner_wheel_rate_linear


@dataclass
class SingleDOFAnalyticalSummary:
    natural_freq_hz: float
    damped_freq_hz: float
    damping_ratio: float
    static_deflection_m: float
    peak_transmissibility: float
    isolation_onset_freq_hz: float  # sqrt(2) * f_n


class SingleDOFSprungModel(DynamicsModel):
    """1-DOF vertical sprung-mass model excited by base elevation z_r(t)."""

    model_name = "SingleDOF_1DOF"

    def __init__(
        self,
        sprung_mass: float,
        k_eq: float = 18000.0,
        c_eq: float = 1100.0,
        nonlinear_axle: Optional[AxleSuspensionParams] = None,
        road: Optional[RoadProfile] = None,
        speed_mps: float = 5.0,
        base_fn: Optional[Callable[[float], Tuple[float, float]]] = None,
    ) -> None:
        self.m_s = float(sprung_mass)
        self.nonlinear_axle = nonlinear_axle
        if nonlinear_axle is not None:
            kw, cw = corner_wheel_rate_linear(nonlinear_axle)
            self.k_eq = kw
            self.c_eq = cw
            self.provenance = Provenance.SIM_L2
        else:
            self.k_eq = float(k_eq)
            self.c_eq = float(c_eq)
            self.provenance = Provenance.SIM_L1
        self.road = road
        self.speed_mps = float(speed_mps)
        self.base_fn = base_fn

    @property
    def state_names(self) -> Tuple[str, ...]:
        return ("z_s", "v_s")

    def analytical_summary(self) -> SingleDOFAnalyticalSummary:
        wn = math.sqrt(self.k_eq / self.m_s)
        fn = wn / (2.0 * math.pi)
        zeta = self.c_eq / (2.0 * math.sqrt(self.k_eq * self.m_s))
        fd = fn * math.sqrt(max(0.0, 1.0 - zeta ** 2))
        delta_st = (self.m_s * 9.80665) / self.k_eq
        # Peak displacement transmissibility across r = omega / wn
        r_grid = np.linspace(0.0, 3.0, 2000)
        tr = np.sqrt((1.0 + (2.0 * zeta * r_grid) ** 2) / ((1.0 - r_grid ** 2) ** 2 + (2.0 * zeta * r_grid) ** 2))
        return SingleDOFAnalyticalSummary(
            natural_freq_hz=fn,
            damped_freq_hz=fd,
            damping_ratio=zeta,
            static_deflection_m=delta_st,
            peak_transmissibility=float(np.max(tr)),
            isolation_onset_freq_hz=math.sqrt(2.0) * fn,
        )

    def frequency_response(self, freqs_hz: np.ndarray) -> Dict[str, np.ndarray]:
        """Exact L1 complex frequency response functions H_{z_s / z_r}(f) and H_{ddot{z}_s / z_r}(f)."""
        f = np.asarray(freqs_hz, dtype=float)
        w = 2.0 * np.pi * f
        wn = math.sqrt(self.k_eq / self.m_s)
        zeta = self.c_eq / (2.0 * math.sqrt(self.k_eq * self.m_s))
        r = w / wn
        h_disp = (1.0 + 2j * zeta * r) / ((1.0 - r ** 2) + 2j * zeta * r)
        h_acc = -(w ** 2) * h_disp
        h_rel = -(r ** 2) / ((1.0 - r ** 2) + 2j * zeta * r)
        return {
            "freqs_hz": f,
            "H_disp": h_disp,
            "H_acc": h_acc,
            "H_rel": h_rel,
            "mag_disp": np.abs(h_disp),
            "mag_acc": np.abs(h_acc),
        }

    def analytical_free_decay(self, t: np.ndarray, z0: float, v0: float = 0.0) -> np.ndarray:
        """Exact closed-form free vibration solution z_s(t) for zero base excitation."""
        t_arr = np.asarray(t, dtype=float)
        wn = math.sqrt(self.k_eq / self.m_s)
        zeta = self.c_eq / (2.0 * math.sqrt(self.k_eq * self.m_s))
        if zeta < 1.0 - 1e-12:
            wd = wn * math.sqrt(1.0 - zeta ** 2)
            a = z0
            b = (v0 + zeta * wn * z0) / wd
            return np.exp(-zeta * wn * t_arr) * (a * np.cos(wd * t_arr) + b * np.sin(wd * t_arr))
        if abs(zeta - 1.0) <= 1e-12:
            return np.exp(-wn * t_arr) * (z0 + (v0 + wn * z0) * t_arr)
        s1 = -wn * (zeta - math.sqrt(zeta ** 2 - 1.0))
        s2 = -wn * (zeta + math.sqrt(zeta ** 2 - 1.0))
        c1 = (v0 - s2 * z0) / (s1 - s2)
        c2 = z0 - c1
        return c1 * np.exp(s1 * t_arr) + c2 * np.exp(s2 * t_arr)

    def _eval_base(self, t: float) -> Tuple[float, float]:
        if self.base_fn is not None:
            return self.base_fn(t)
        if self.road is not None:
            zl, _, vzl, _ = self.road.eval_temporal(t, self.speed_mps, 0.0)
            return float(zl), float(vzl)
        return 0.0, 0.0

    def _susp_force(self, jounce: float | np.ndarray, jounce_vel: float | np.ndarray) -> np.ndarray:
        if self.nonlinear_axle is not None:
            return corner_suspension_wheel_force(jounce, jounce_vel, self.nonlinear_axle)
        return self.k_eq * np.asarray(jounce) + self.c_eq * np.asarray(jounce_vel)

    def rhs(self, t: float, x: np.ndarray) -> np.ndarray:
        zs, vs = float(x[0]), float(x[1])
        zr, vzr = self._eval_base(t)
        jounce = zr - zs
        jounce_vel = vzr - vs
        f_up = float(self._susp_force(jounce, jounce_vel))
        return np.array([vs, f_up / self.m_s], dtype=float)

    def total_mechanical_energy(self, states: np.ndarray) -> np.ndarray:
        """Kinetic + linear potential energy [J] for zero-base undamped conservation tests."""
        zs = states[:, 0]
        vs = states[:, 1]
        return 0.5 * self.m_s * (vs ** 2) + 0.5 * self.k_eq * (zs ** 2)

    def compute_outputs(self, t: np.ndarray, states: np.ndarray) -> Dict[str, np.ndarray]:
        zs = states[:, 0]
        vs = states[:, 1]
        if self.base_fn is not None:
            pairs = np.array([self.base_fn(float(ti)) for ti in t])
            zr, vzr = pairs[:, 0], pairs[:, 1]
        elif self.road is not None:
            zr, _, vzr, _ = self.road.eval_temporal(t, self.speed_mps, 0.0)
        else:
            zr = np.zeros_like(t)
            vzr = np.zeros_like(t)
        jounce = zr - zs
        jounce_vel = vzr - vs
        f_susp = self._susp_force(jounce, jounce_vel)
        acc_s = f_susp / self.m_s
        return {
            "z_r": zr,
            "v_r": vzr,
            "jounce": jounce,
            "a_s": acc_s,
            "F_susp": f_susp,
        }
