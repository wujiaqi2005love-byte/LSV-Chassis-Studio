"""Model 2: 2-DOF Quarter-Car Vertical Dynamics Model (L0 Closed-Form, L1 Frequency Domain, L2 Nonlinear).

Linear governing equations (deviations from static equilibrium):
  m_s * ddot(z_s) + c_s * (dot(z_s) - dot(z_u)) + k_s * (z_s - z_u) = 0
  m_u * ddot(z_u) - c_s * (dot(z_s) - dot(z_u)) - k_s * (z_s - z_u)
                  + c_t * (dot(z_u) - dot(z_r)) + k_t * (z_u - z_r) = 0

Includes:
  - Exact L0 Gobbi & Mastinu (2001) / Hrovat (1997) closed-form RMS solutions on ISO 8608 (w=2) random roads
    plus closed-form comfort-optimal and road-holding-optimal damping coefficients!
  - Exact L1 state-space Lyapunov covariance and frequency-response integration
  - L2 nonlinear time-domain ODE with asymmetric digressive damper, progressive spring, bump stops,
    and unilateral tire lift-off (F_z >= 0)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple
import math
import numpy as np
from scipy.linalg import solve_continuous_lyapunov

from lsvchassis.data.provenance import Provenance
from lsvchassis.dynamics.base import DynamicsModel, GRAVITY
from lsvchassis.dynamics.parameters import AxleSuspensionParams, TireParams, VehicleConfig
from lsvchassis.dynamics.road import ISO_8608_GD_N0, RoadProfile, iso8608_psd_temporal
from lsvchassis.dynamics.suspension import corner_suspension_wheel_force, corner_wheel_rate_linear
from lsvchassis.dynamics.tire import tire_vertical_force


@dataclass
class QuarterCarL0Analytical:
    """Closed-form L0 metrics for a linear 2-DOF quarter-car on an ISO 8608 waviness w=2 road."""

    f_sprung_hz: float
    f_unsprung_hz: float
    ride_rate_n_per_m: float
    damping_ratio_sprung: float
    rms_sprung_acc_mps2: float
    rms_susp_travel_m: float
    rms_tire_deflection_m: float
    rms_dynamic_tire_load_n: float
    static_tire_load_n: float
    c_opt_comfort_ns_per_m: float
    c_opt_road_holding_ns_per_m: float


class QuarterCarModel(DynamicsModel):
    """2-DOF quarter-car vertical model supporting linear (L0/L1) and nonlinear (L2) physics."""

    model_name = "QuarterCar_2DOF"

    def __init__(
        self,
        m_s: float,
        m_u: float,
        k_s: float = 18000.0,
        c_s: float = 1100.0,
        k_t: float = 95000.0,
        c_t: float = 0.0,
        nonlinear: bool = False,
        axle_params: Optional[AxleSuspensionParams] = None,
        tire_params: Optional[TireParams] = None,
        road: Optional[RoadProfile] = None,
        speed_mps: float = 6.0,
        road_fn: Optional[Callable[[float], Tuple[float, float]]] = None,
    ) -> None:
        self.m_s = float(m_s)
        self.m_u = float(m_u)
        self.nonlinear = bool(nonlinear)
        self.axle_params = axle_params
        self.tire_params = tire_params

        if axle_params is not None:
            kw, cw = corner_wheel_rate_linear(axle_params)
            self.k_s = kw
            self.c_s = cw
        else:
            self.k_s = float(k_s)
            self.c_s = float(c_s)

        if tire_params is not None:
            self.k_t = tire_params.k_vertical
            self.c_t = tire_params.c_vertical if nonlinear else float(c_t)
        else:
            self.k_t = float(k_t)
            self.c_t = float(c_t)

        self.provenance = Provenance.SIM_L2 if self.nonlinear else Provenance.SIM_L1
        self.road = road
        self.speed_mps = float(speed_mps)
        self.road_fn = road_fn

    @classmethod
    def from_vehicle_config(
        cls,
        cfg: VehicleConfig,
        axle: str = "front",
        load_fraction: float = 0.5,
        nonlinear: bool = True,
        road: Optional[RoadProfile] = None,
        speed_mps: Optional[float] = None,
    ) -> "QuarterCarModel":
        props = cfg.with_load_fraction(load_fraction)
        if axle == "front":
            ax = cfg.front_suspension
            ti = cfg.front_tire
            ms_corner = 0.5 * props["m_sprung"] * (props["b"] / cfg.wheelbase)
        else:
            ax = cfg.rear_suspension
            ti = cfg.rear_tire
            ms_corner = 0.5 * props["m_sprung"] * (props["a"] / cfg.wheelbase)
        v = (0.75 * cfg.max_speed_kmh / 3.6) if speed_mps is None else float(speed_mps)
        return cls(
            m_s=ms_corner,
            m_u=ax.unsprung_mass_corner,
            c_t=ti.c_vertical if nonlinear else 0.0,
            nonlinear=nonlinear,
            axle_params=ax,
            tire_params=ti,
            road=road,
            speed_mps=v,
        )

    @property
    def state_names(self) -> Tuple[str, ...]:
        return ("z_s", "v_s", "z_u", "v_u")

    @property
    def static_tire_load(self) -> float:
        return (self.m_s + self.m_u) * GRAVITY

    def analytical_l0_iso8608(self, road_class: str = "C", speed_mps: Optional[float] = None) -> QuarterCarL0Analytical:
        """Exact closed-form Gobbi & Mastinu (2001) RMS predictions for zero tire damping (c_t = 0)."""
        v = self.speed_mps if speed_mps is None else float(speed_mps)
        gd0 = ISO_8608_GD_N0[road_class.upper()]
        n0 = 0.1
        # Two-sided continuous white velocity intensity q = 2 * pi^2 * G_d(n_0) * n_0^2 * V
        q = 2.0 * (math.pi ** 2) * gd0 * (n0 ** 2) * v

        ms, mu, ks, cs, kt = self.m_s, self.m_u, self.k_s, self.c_s, self.k_t
        kr = (ks * kt) / (ks + kt)
        fs = math.sqrt(kr / ms) / (2.0 * math.pi)
        fu = math.sqrt((ks + kt) / mu) / (2.0 * math.pi)
        zeta = cs / (2.0 * math.sqrt(ks * ms))

        var_acc = 0.5 * q * ((kt * cs) / (ms ** 2) + ((ms + mu) * (ks ** 2)) / (cs * (ms ** 2)))
        var_sws = 0.5 * q * (ms + mu) / cs
        var_td = 0.5 * q * (
            (((ms + mu) ** 3) * (ks ** 2)) / (cs * (ms ** 2) * (kt ** 2))
            - (2.0 * (ms + mu) * mu * ks) / (cs * ms * kt)
            + (mu / cs)
            + (((ms + mu) ** 2) * cs) / ((ms ** 2) * kt)
        )

        c_opt_comfort = ks * math.sqrt((ms + mu) / kt)
        num_rh = (((ms + mu) ** 3) * (ks ** 2)) / ((ms ** 2) * (kt ** 2)) - (2.0 * (ms + mu) * mu * ks) / (ms * kt) + mu
        c_opt_rh = math.sqrt((kt * (ms ** 2) / ((ms + mu) ** 2)) * max(num_rh, 0.0))

        rms_td = math.sqrt(max(var_td, 0.0))
        return QuarterCarL0Analytical(
            f_sprung_hz=fs,
            f_unsprung_hz=fu,
            ride_rate_n_per_m=kr,
            damping_ratio_sprung=zeta,
            rms_sprung_acc_mps2=math.sqrt(max(var_acc, 0.0)),
            rms_susp_travel_m=math.sqrt(max(var_sws, 0.0)),
            rms_tire_deflection_m=rms_td,
            rms_dynamic_tire_load_n=kt * rms_td,
            static_tire_load_n=self.static_tire_load,
            c_opt_comfort_ns_per_m=c_opt_comfort,
            c_opt_road_holding_ns_per_m=c_opt_rh,
        )

    def lyapunov_covariance_iso8608(self, road_class: str = "C", speed_mps: Optional[float] = None) -> Dict[str, float]:
        """Exact L1 state-space Lyapunov covariance solution (for c_t = 0 check against L0 closed form)."""
        v = self.speed_mps if speed_mps is None else float(speed_mps)
        gd0 = ISO_8608_GD_N0[road_class.upper()]
        q = 2.0 * (math.pi ** 2) * gd0 * (0.1 ** 2) * v
        ms, mu, ks, cs, kt = self.m_s, self.m_u, self.k_s, self.c_s, self.k_t
        # State: [z_s - z_u, v_s, z_u - z_r, v_u]
        A = np.array(
            [
                [0.0, 1.0, 0.0, -1.0],
                [-ks / ms, -cs / ms, 0.0, cs / ms],
                [0.0, 0.0, 0.0, 1.0],
                [ks / mu, cs / mu, -kt / mu, -cs / mu],
            ],
            dtype=float,
        )
        B = np.array([[0.0], [0.0], [-1.0], [0.0]], dtype=float)
        P = solve_continuous_lyapunov(A, -B @ B.T * q)
        c_acc = np.array([-ks / ms, -cs / ms, 0.0, cs / ms], dtype=float)
        return {
            "rms_sprung_acc_mps2": float(np.sqrt(c_acc @ P @ c_acc)),
            "rms_susp_travel_m": float(np.sqrt(P[0, 0])),
            "rms_tire_deflection_m": float(np.sqrt(P[2, 2])),
            "rms_dynamic_tire_load_n": float(kt * np.sqrt(P[2, 2])),
        }

    def frequency_response(self, freqs_hz: np.ndarray) -> Dict[str, np.ndarray]:
        """Exact 2x2 matrix frequency response functions wrt road elevation z_r(f)."""
        f = np.asarray(freqs_hz, dtype=float)
        w = 2.0 * np.pi * f
        ms, mu, ks, cs, kt, ct = self.m_s, self.m_u, self.k_s, self.c_s, self.k_t, self.c_t

        # (-w^2 M + i*w*C + K) [Z_s; Z_u] = [0; (kt + i*w*ct)] Z_r
        z11 = -ms * (w ** 2) + 1j * w * cs + ks
        z12 = -(ks + 1j * w * cs)
        z22 = -mu * (w ** 2) + 1j * w * (cs + ct) + (ks + kt)
        det = z11 * z22 - z12 * z12
        rhs_u = kt + 1j * w * ct

        h_zs = (-z12 * rhs_u) / det
        h_zu = (z11 * rhs_u) / det
        h_acc = -(w ** 2) * h_zs
        h_sws = h_zs - h_zu
        h_td = h_zu - 1.0
        h_fz = (kt + 1j * w * ct) * (-h_td)
        return {
            "freqs_hz": f,
            "H_zs": h_zs,
            "H_zu": h_zu,
            "H_acc": h_acc,
            "H_sws": h_sws,
            "H_td": h_td,
            "H_fz": h_fz,
        }

    def frequency_domain_rms_iso8608(
        self,
        road_class: str = "C",
        speed_mps: Optional[float] = None,
        f_min: float = 0.05,
        f_max: float = 80.0,
        n_freq: int = 8000,
    ) -> Dict[str, float]:
        """Integrate L1 PSD = |H(f)|^2 * G_zr(f) over [f_min, f_max] Hz."""
        v = self.speed_mps if speed_mps is None else float(speed_mps)
        freqs = np.linspace(f_min, f_max, n_freq)
        gz = iso8608_psd_temporal(freqs, v, road_class=road_class)
        frf = self.frequency_response(freqs)
        return {
            "rms_sprung_acc_mps2": float(np.sqrt(np.trapezoid(np.abs(frf["H_acc"]) ** 2 * gz, freqs))),
            "rms_susp_travel_m": float(np.sqrt(np.trapezoid(np.abs(frf["H_sws"]) ** 2 * gz, freqs))),
            "rms_tire_deflection_m": float(np.sqrt(np.trapezoid(np.abs(frf["H_td"]) ** 2 * gz, freqs))),
            "rms_dynamic_tire_load_n": float(np.sqrt(np.trapezoid(np.abs(frf["H_fz"]) ** 2 * gz, freqs))),
        }

    def _eval_road(self, t: float) -> Tuple[float, float]:
        if self.road_fn is not None:
            return self.road_fn(t)
        if self.road is not None:
            zl, _, vzl, _ = self.road.eval_temporal(t, self.speed_mps, 0.0)
            return float(zl), float(vzl)
        return 0.0, 0.0

    def _forces(
        self,
        zs: float | np.ndarray,
        vs: float | np.ndarray,
        zu: float | np.ndarray,
        vu: float | np.ndarray,
        zr: float | np.ndarray,
        vr: float | np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (F_susp_dynamic, F_tire_dynamic) upward [N]."""
        jounce = np.asarray(zu) - np.asarray(zs)
        jounce_vel = np.asarray(vu) - np.asarray(vs)
        tire_comp_dyn = np.asarray(zr) - np.asarray(zu)
        tire_vel_dyn = np.asarray(vr) - np.asarray(vu)

        if self.nonlinear and self.axle_params is not None:
            f_susp = corner_suspension_wheel_force(jounce, jounce_vel, self.axle_params)
        else:
            f_susp = self.k_s * jounce + self.c_s * jounce_vel

        if self.nonlinear:
            fz_static = self.static_tire_load
            delta_st = fz_static / self.k_t
            if self.tire_params is not None:
                fz_total = tire_vertical_force(delta_st + tire_comp_dyn, tire_vel_dyn, self.tire_params, allow_liftoff=True)
            else:
                in_contact = (delta_st + tire_comp_dyn) > 0.0
                fz_total = np.where(in_contact, np.maximum(0.0, self.k_t * (delta_st + tire_comp_dyn) + self.c_t * tire_vel_dyn), 0.0)
            f_tire_dyn = fz_total - fz_static
        else:
            f_tire_dyn = self.k_t * tire_comp_dyn + self.c_t * tire_vel_dyn

        return np.asarray(f_susp), np.asarray(f_tire_dyn)

    def rhs(self, t: float, x: np.ndarray) -> np.ndarray:
        zs, vs, zu, vu = float(x[0]), float(x[1]), float(x[2]), float(x[3])
        zr, vr = self._eval_road(t)
        f_susp, f_tire_dyn = self._forces(zs, vs, zu, vu, zr, vr)
        fs = float(f_susp)
        ft = float(f_tire_dyn)
        a_s = fs / self.m_s
        a_u = (ft - fs) / self.m_u
        return np.array([vs, a_s, vu, a_u], dtype=float)

    def total_mechanical_energy(self, states: np.ndarray) -> np.ndarray:
        """Total mechanical energy [J] for zero-road undamped linear verification."""
        zs, vs, zu, vu = states[:, 0], states[:, 1], states[:, 2], states[:, 3]
        ke = 0.5 * self.m_s * (vs ** 2) + 0.5 * self.m_u * (vu ** 2)
        pe = 0.5 * self.k_s * ((zu - zs) ** 2) + 0.5 * self.k_t * (zu ** 2)
        return ke + pe

    def compute_outputs(self, t: np.ndarray, states: np.ndarray) -> Dict[str, np.ndarray]:
        zs, vs, zu, vu = states[:, 0], states[:, 1], states[:, 2], states[:, 3]
        if self.road_fn is not None:
            pairs = np.array([self.road_fn(float(ti)) for ti in t])
            zr, vr = pairs[:, 0], pairs[:, 1]
        elif self.road is not None:
            zr, _, vr, _ = self.road.eval_temporal(t, self.speed_mps, 0.0)
        else:
            zr = np.zeros_like(t)
            vr = np.zeros_like(t)
        f_susp, f_tire_dyn = self._forces(zs, vs, zu, vu, zr, vr)
        fz_total = f_tire_dyn + self.static_tire_load
        return {
            "z_r": zr,
            "v_r": vr,
            "a_s": f_susp / self.m_s,
            "a_u": (f_tire_dyn - f_susp) / self.m_u,
            "jounce": zu - zs,
            "susp_travel": zs - zu,
            "tire_deflection_dyn": zu - zr,
            "F_susp_dyn": f_susp,
            "F_z_dyn": f_tire_dyn,
            "F_z_total": fz_total,
            "liftoff_flag": (fz_total <= 1e-6).astype(float),
        }
