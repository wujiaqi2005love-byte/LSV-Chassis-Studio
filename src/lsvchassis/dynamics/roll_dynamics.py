"""Model 4: Roll Plane Dynamics, Lateral Load Transfer, and Rollover Stability Model (L0 & L2).

Formulates the 2-DOF coupled sprung-roll / unsprung-roll plane dynamics under lateral
acceleration a_y(t) and cross-slope / asymmetric road elevation (z_L(t), z_R(t)):
  Sprung roll about roll axis (roll moment arm h' = h_s - h_rc):
    (I_xx + m_s * h'^2) * ddot(phi) + C_phi_s * (dot(phi) - dot(phi_u))
      + K_phi_s * (phi - phi_u) - m_s * g * h' * sin(phi) = m_s * a_y(t) * h' * cos(phi)
  Unsprung / axle roll phi_u:
    I_xx_u * ddot(phi_u) + C_phi_t * (dot(phi_u) - dot(phi_r)) + K_phi_t * (phi_u - phi_r)
      - C_phi_s * (dot(phi) - dot(phi_u)) - K_phi_s * (phi - phi_u) = 0

Distinguishes independent suspension (spring track == wheel track T) from solid-axle
suspension (spring track T_s < wheel track T => K_phi_axle = 0.5 * K_w * T_s^2 + K_arb),
which is critical for narrow-track golf carts and high-roof sightseeing vehicles!
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple
import math
import numpy as np

from lsvchassis.data.provenance import Provenance
from lsvchassis.dynamics.base import DynamicsModel, GRAVITY
from lsvchassis.dynamics.parameters import AxleSuspensionParams, VehicleConfig
from lsvchassis.dynamics.suspension import corner_suspension_wheel_force, corner_wheel_rate_linear
from lsvchassis.dynamics.tire import tire_vertical_force


@dataclass
class RollPlaneAnalyticalSummary:
    ssf_front: float
    ssf_rear: float
    ssf_mean: float                 # T_eff / (2 * h_cg)
    roll_center_height_cg_m: float  # interpolated roll axis height below sprung CG
    roll_arm_m: float               # h' = h_s - h_rc
    k_phi_front_nm_per_rad: float
    k_phi_rear_nm_per_rad: float
    k_phi_total_elastic_nm_per_rad: float  # combined series suspension+tire roll stiffness
    front_roll_stiffness_share: float
    roll_gradient_deg_per_g: float
    quasi_static_rollover_ay_g: float      # SSF diminished by roll-induced CG lateral shift!
    roll_natural_freq_hz: float


def axle_roll_rate_linear(axle: AxleSuspensionParams, wheel_track: float) -> Tuple[float, float]:
    """Return (K_phi_susp, C_phi_susp) [N*m/rad, N*m*s/rad] for one axle."""
    kw, cw = corner_wheel_rate_linear(axle)
    eff_track = axle.spring_track if axle.topology == "solid_axle" else wheel_track
    k_phi = 0.5 * kw * (eff_track ** 2) + axle.anti_roll_bar_k
    c_phi = 0.5 * cw * (eff_track ** 2)
    return k_phi, c_phi


class RollPlaneModel(DynamicsModel):
    """2-DOF sprung + unsprung roll dynamics model with unilateral inside-wheel lift-off & LTR tracking."""

    model_name = "RollDynamics_2DOF"

    def __init__(
        self,
        cfg: VehicleConfig,
        load_fraction: float = 1.0,
        nonlinear: bool = True,
        ay_fn: Optional[Callable[[float], float]] = None,
        road_bank_fn: Optional[Callable[[float], Tuple[float, float]]] = None,
    ) -> None:
        self.cfg = cfg
        self.props = cfg.with_load_fraction(load_fraction)
        self.nonlinear = bool(nonlinear)
        self.provenance = Provenance.SIM_L2 if nonlinear else Provenance.SIM_L1
        self.ay_fn = ay_fn
        self.road_bank_fn = road_bank_fn

        self.m_tot = self.props["m_total"]
        self.m_s = self.props["m_sprung"]
        self.m_u = self.props["m_uf"] + self.props["m_ur"]
        self.a = self.props["a"]
        self.b = self.props["b"]
        self.L = cfg.wheelbase
        self.h_cg = self.props["h_cg"]
        self.h_s = self.props["h_sprung"]

        # Roll axis height at longitudinal sprung CG
        self.h_rc_f = cfg.front_suspension.roll_center_height
        self.h_rc_r = cfg.rear_suspension.roll_center_height
        self.h_rc = (self.h_rc_f * self.b + self.h_rc_r * self.a) / self.L
        self.h_arm = max(0.02, self.h_s - self.h_rc)

        self.I_xx_rc = self.props["I_xx"] + self.m_s * (self.h_arm ** 2)
        self.T_f = cfg.track_front
        self.T_r = cfg.track_rear
        self.T_eff = 0.5 * (self.T_f + self.T_r)
        self.I_xx_u = (
            0.25 * self.props["m_uf"] * (self.T_f ** 2)
            + 0.25 * self.props["m_ur"] * (self.T_r ** 2)
        )

        kpf, cpf = axle_roll_rate_linear(cfg.front_suspension, self.T_f)
        kpr, cpr = axle_roll_rate_linear(cfg.rear_suspension, self.T_r)
        self.K_phi_f, self.C_phi_f = kpf, cpf
        self.K_phi_r, self.C_phi_r = kpr, cpr
        self.K_phi_s = kpf + kpr
        self.C_phi_s = cpf + cpr

        self.K_phi_tf = 0.5 * cfg.front_tire.k_vertical * (self.T_f ** 2)
        self.K_phi_tr = 0.5 * cfg.rear_tire.k_vertical * (self.T_r ** 2)
        self.K_phi_t = self.K_phi_tf + self.K_phi_tr
        self.C_phi_t = (
            0.5 * cfg.front_tire.c_vertical * (self.T_f ** 2)
            + 0.5 * cfg.rear_tire.c_vertical * (self.T_r ** 2)
        ) if nonlinear else 0.0

    @property
    def state_names(self) -> Tuple[str, ...]:
        return ("phi", "p_roll", "phi_u", "p_roll_u")

    def analytical_summary(self) -> RollPlaneAnalyticalSummary:
        ssf_f = self.T_f / (2.0 * self.h_cg)
        ssf_r = self.T_r / (2.0 * self.h_cg)
        ssf_mean = (self.T_f * (self.b / self.L) + self.T_r * (self.a / self.L)) / (2.0 * self.h_cg)

        # Combined suspension-in-series-with-tire roll stiffness per axle
        k_el_f = (self.K_phi_f * self.K_phi_tf) / (self.K_phi_f + self.K_phi_tf)
        k_el_r = (self.K_phi_r * self.K_phi_tr) / (self.K_phi_r + self.K_phi_tr)
        k_el_tot = k_el_f + k_el_r
        k_eff = max(1e-3, k_el_tot - self.m_s * GRAVITY * self.h_arm)

        # Roll angle per g of lateral acceleration: phi / (a_y / g) = m_s * g * h' / (K_el - m_s * g * h')
        rg_rad_per_g = (self.m_s * GRAVITY * self.h_arm) / k_eff
        rg_deg_per_g = math.degrees(rg_rad_per_g)

        # Quasi-static rollover threshold including lateral CG migration h' * phi (Gillespie Ch. 9):
        # a_y,rollover / g = SSF / (1 + (m_s / m_tot) * (h' / h_cg) * rg_rad_per_g)
        compliance_loss = 1.0 + (self.m_s / self.m_tot) * (self.h_arm / self.h_cg) * rg_rad_per_g
        ay_crit_g = ssf_mean / compliance_loss

        fn_roll = math.sqrt(max(self.K_phi_s - self.m_s * GRAVITY * self.h_arm, 1.0) / self.I_xx_rc) / (2.0 * math.pi)
        return RollPlaneAnalyticalSummary(
            ssf_front=ssf_f,
            ssf_rear=ssf_r,
            ssf_mean=ssf_mean,
            roll_center_height_cg_m=self.h_rc,
            roll_arm_m=self.h_arm,
            k_phi_front_nm_per_rad=self.K_phi_f,
            k_phi_rear_nm_per_rad=self.K_phi_r,
            k_phi_total_elastic_nm_per_rad=k_el_tot,
            front_roll_stiffness_share=k_el_f / max(k_el_tot, 1e-6),
            roll_gradient_deg_per_g=rg_deg_per_g,
            quasi_static_rollover_ay_g=ay_crit_g,
            roll_natural_freq_hz=fn_roll,
        )

    def _moments_and_wheel_loads(
        self,
        phi: float | np.ndarray,
        p: float | np.ndarray,
        phi_u: float | np.ndarray,
        pu: float | np.ndarray,
        ay: float | np.ndarray,
        phi_r: float | np.ndarray,
        pr: float | np.ndarray,
    ):
        dphi = np.asarray(phi) - np.asarray(phi_u)
        dp = np.asarray(p) - np.asarray(pu)

        if self.nonlinear:
            # Left/right spring deflections at effective spring track
            ts_f = self.cfg.front_suspension.spring_track if self.cfg.front_suspension.topology == "solid_axle" else self.T_f
            ts_r = self.cfg.rear_suspension.spring_track if self.cfg.rear_suspension.topology == "solid_axle" else self.T_r

            # phi > 0 raises left (+y), so jounce_L = -0.5 * T_s * dphi, jounce_R = +0.5 * T_s * dphi
            f_fl = corner_suspension_wheel_force(-0.5 * ts_f * dphi, -0.5 * ts_f * dp, self.cfg.front_suspension)
            f_fr = corner_suspension_wheel_force(+0.5 * ts_f * dphi, +0.5 * ts_f * dp, self.cfg.front_suspension)
            f_rl = corner_suspension_wheel_force(-0.5 * ts_r * dphi, -0.5 * ts_r * dp, self.cfg.rear_suspension)
            f_rr = corner_suspension_wheel_force(+0.5 * ts_r * dphi, +0.5 * ts_r * dp, self.cfg.rear_suspension)

            # Restoring roll moment from suspension (+ opposes +dphi)
            m_susp_f = 0.5 * ts_f * (f_fr - f_fl) + self.cfg.front_suspension.anti_roll_bar_k * dphi
            m_susp_r = 0.5 * ts_r * (f_rr - f_rl) + self.cfg.rear_suspension.anti_roll_bar_k * dphi
            m_susp = m_susp_f + m_susp_r

            # Tire vertical forces with unilateral lift-off at left/right wheels + geometric roll-center load transfer
            dphi_t = np.asarray(phi_u) - np.asarray(phi_r)
            dp_t = np.asarray(pu) - np.asarray(pr)
            fzf_0 = 0.5 * self.props["F_zf_static"]
            fzr_0 = 0.5 * self.props["F_zr_static"]
            df0 = fzf_0 / self.cfg.front_tire.k_vertical
            dr0 = fzr_0 / self.cfg.rear_tire.k_vertical

            # Include non-rolling geometric load transfer through roll center + unsprung CG
            ay_arr = np.asarray(ay)
            dfz_geom_f = (
                (self.m_s * (self.b / self.L) * self.h_rc_f + self.props["m_uf"] * self.cfg.front_tire.unloaded_radius)
                * ay_arr / self.T_f
            )
            dfz_geom_r = (
                (self.m_s * (self.a / self.L) * self.h_rc_r + self.props["m_ur"] * self.cfg.rear_tire.unloaded_radius)
                * ay_arr / self.T_r
            )
            # In a left turn (ay > 0), right wheels (+load) compress, left wheels (-load) unload
            fz_fl = tire_vertical_force(df0 - 0.5 * self.T_f * dphi_t - dfz_geom_f / self.cfg.front_tire.k_vertical, -0.5 * self.T_f * dp_t, self.cfg.front_tire, allow_liftoff=True)
            fz_fr = tire_vertical_force(df0 + 0.5 * self.T_f * dphi_t + dfz_geom_f / self.cfg.front_tire.k_vertical, +0.5 * self.T_f * dp_t, self.cfg.front_tire, allow_liftoff=True)
            fz_rl = tire_vertical_force(dr0 - 0.5 * self.T_r * dphi_t - dfz_geom_r / self.cfg.rear_tire.k_vertical, -0.5 * self.T_r * dp_t, self.cfg.rear_tire, allow_liftoff=True)
            fz_rr = tire_vertical_force(dr0 + 0.5 * self.T_r * dphi_t + dfz_geom_r / self.cfg.rear_tire.k_vertical, +0.5 * self.T_r * dp_t, self.cfg.rear_tire, allow_liftoff=True)

            # Subtract geometric offset moment already balanced at roll center so unsprung equation tracks elastic roll
            m_tire = (
                0.5 * self.T_f * ((fz_fr - fz_fl) - 2.0 * dfz_geom_f)
                + 0.5 * self.T_r * ((fz_rr - fz_rl) - 2.0 * dfz_geom_r)
            )
        else:
            m_susp = self.K_phi_s * dphi + self.C_phi_s * dp
            dphi_t = np.asarray(phi_u) - np.asarray(phi_r)
            dp_t = np.asarray(pu) - np.asarray(pr)
            m_tire = self.K_phi_t * dphi_t + self.C_phi_t * dp_t
            ay_arr = np.asarray(ay)
            dfz_f = (self.K_phi_tf * dphi_t + (self.m_s * (self.b / self.L) * self.h_rc_f + self.props["m_uf"] * self.cfg.front_tire.unloaded_radius) * ay_arr) / self.T_f
            dfz_r = (self.K_phi_tr * dphi_t + (self.m_s * (self.a / self.L) * self.h_rc_r + self.props["m_ur"] * self.cfg.rear_tire.unloaded_radius) * ay_arr) / self.T_r
            fz_fl = 0.5 * self.props["F_zf_static"] - dfz_f
            fz_fr = 0.5 * self.props["F_zf_static"] + dfz_f
            fz_rl = 0.5 * self.props["F_zr_static"] - dfz_r
            fz_rr = 0.5 * self.props["F_zr_static"] + dfz_r

        return m_susp, m_tire, fz_fl, fz_fr, fz_rl, fz_rr

    def rhs(self, t: float, x: np.ndarray) -> np.ndarray:
        phi, p, phi_u, pu = (float(v) for v in x)
        ay = float(self.ay_fn(t)) if self.ay_fn is not None else 0.0
        phi_r, pr = self.road_bank_fn(t) if self.road_bank_fn is not None else (0.0, 0.0)

        m_susp, m_tire, *_ = self._moments_and_wheel_loads(phi, p, phi_u, pu, ay, phi_r, pr)
        ms_val = float(m_susp)
        mt_val = float(m_tire)

        grav = self.m_s * GRAVITY * self.h_arm * (math.sin(phi) if self.nonlinear else phi)
        inert = self.m_s * ay * self.h_arm * (math.cos(phi) if self.nonlinear else 1.0)

        p_dot = (-ms_val + grav + inert) / self.I_xx_rc
        pu_dot = (ms_val - mt_val) / self.I_xx_u
        return np.array([p, p_dot, pu, pu_dot], dtype=float)

    def compute_outputs(self, t: np.ndarray, states: np.ndarray) -> Dict[str, np.ndarray]:
        phi, p, phi_u, pu = (states[:, i] for i in range(4))
        ay = np.array([self.ay_fn(float(ti)) for ti in t]) if self.ay_fn is not None else np.zeros_like(t)
        if self.road_bank_fn is not None:
            pairs = np.array([self.road_bank_fn(float(ti)) for ti in t])
            phi_r, pr = pairs[:, 0], pairs[:, 1]
        else:
            phi_r = pr = np.zeros_like(t)

        _, _, fz_fl, fz_fr, fz_rl, fz_rr = self._moments_and_wheel_loads(phi, p, phi_u, pu, ay, phi_r, pr)
        fz_left = fz_fl + fz_rl
        fz_right = fz_fr + fz_rr
        ltr = (fz_right - fz_left) / np.maximum(fz_right + fz_left, 1.0)
        return {
            "a_y": ay,
            "roll_deg": np.degrees(phi),
            "axle_roll_deg": np.degrees(phi_u),
            "F_z_FL": fz_fl,
            "F_z_FR": fz_fr,
            "F_z_RL": fz_rl,
            "F_z_RR": fz_rr,
            "LTR": ltr,
            "abs_LTR": np.abs(ltr),
        }
