"""Model 5: 7-DOF Full-Vehicle Vertical Dynamics Model (Heave, Pitch, Roll + 4 Unsprung Corners).

Generalized coordinates (ISO 8855):
  q = [z_s, theta, phi, z_{u,FL}, z_{u,FR}, z_{u,RL}, z_{u,RR}]^T   (7 DOFs, 14 state variables)

Supports:
  - Both independent-corner kinematics and solid-axle spring-track kinematics (where spring track T_s < wheel track T
    reduces roll stiffness relative to heave stiffness on leaf-spring rear axles of golf carts / sightseeing vehicles!)
  - Front and rear anti-roll bars
  - Exact L1 7x7 frequency-response matrix & 2-track spatial-coherence PSD integration (with wheelbase phase lag exp(-i*w*L/V))
  - Full L2 nonlinear time-domain integration (progressive/helper springs, leaf-spring friction hysteresis,
    asymmetric digressive dampers, bump stops, and unilateral wheel lift-off at all 4 corners)
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple
import math
import numpy as np
from scipy.linalg import eigh

from lsvchassis.data.provenance import Provenance
from lsvchassis.dynamics.base import CORNERS, DynamicsModel
from lsvchassis.dynamics.parameters import VehicleConfig
from lsvchassis.dynamics.road import RoadProfile, iso8608_psd_temporal
from lsvchassis.dynamics.suspension import corner_suspension_wheel_force, corner_wheel_rate_linear
from lsvchassis.dynamics.tire import tire_vertical_force


class FullVehicle7DOFVertical(DynamicsModel):
    """7-DOF full-vehicle vertical ride & obstacle dynamics model (L1 linear & L2 nonlinear)."""

    model_name = "FullVehicleVertical_7DOF"

    def __init__(
        self,
        cfg: VehicleConfig,
        load_fraction: float = 0.5,
        nonlinear: bool = True,
        road: Optional[RoadProfile] = None,
        speed_mps: Optional[float] = None,
        use_enveloping: bool = False,
    ) -> None:
        self.cfg = cfg
        self.load_fraction = float(load_fraction)
        self.props = cfg.with_load_fraction(load_fraction)
        self.nonlinear = bool(nonlinear)
        self.provenance = Provenance.SIM_L2 if nonlinear else Provenance.SIM_L1
        self.speed_mps = (0.75 * cfg.max_speed_kmh / 3.6) if speed_mps is None else float(speed_mps)

        if road is not None and use_enveloping:
            # Effective contact patch chord length ~ 2 * sqrt(2 * R * delta_static)
            fz_c = 0.5 * self.props["F_zf_static"]
            dt = fz_c / cfg.front_tire.k_vertical
            lc = 1.6 * math.sqrt(max(0.0, 2.0 * cfg.front_tire.unloaded_radius * dt))
            self.road = road.enveloped(lc)
        else:
            self.road = road

        self.m_s = self.props["m_sprung"]
        self.I_yy = self.props["I_yy"]
        self.I_xx = self.props["I_xx"]
        self.a = self.props["a"]
        self.b = self.props["b"]
        self.L = cfg.wheelbase
        self.T_f = cfg.track_front
        self.T_r = cfg.track_rear
        self.m_uf_c = cfg.front_suspension.unsprung_mass_corner
        self.m_ur_c = cfg.rear_suspension.unsprung_mass_corner

        # Effective lateral spring attachment tracks (solid axle uses spring_track, independent uses wheel track)
        self.ts_f = cfg.front_suspension.spring_track if cfg.front_suspension.topology == "solid_axle" else self.T_f
        self.ts_r = cfg.rear_suspension.spring_track if cfg.rear_suspension.topology == "solid_axle" else self.T_r

        # Build 4x7 kinematic jounce matrix B_susp such that j_susp = B_susp @ q
        # For solid axle with wheel displacements (z_L, z_R) at track T and springs at track T_s:
        #   axle heave = 0.5*(z_L + z_R), axle roll = (z_L - z_R)/T
        #   z_{u,spring,L/R} = 0.5*(z_L + z_R) +/- 0.5 * T_s * (z_L - z_R)/T
        # Notice when T_s == T (independent), this simplifies identically to z_L and z_R!
        rf_p = 0.5 * (1.0 + self.ts_f / self.T_f)
        rf_m = 0.5 * (1.0 - self.ts_f / self.T_f)
        rr_p = 0.5 * (1.0 + self.ts_r / self.T_r)
        rr_m = 0.5 * (1.0 - self.ts_r / self.T_r)

        self.B_susp = np.array(
            [
                [-1.0, +self.a, -0.5 * self.ts_f, rf_p, rf_m, 0.0, 0.0],  # FL spring location jounce
                [-1.0, +self.a, +0.5 * self.ts_f, rf_m, rf_p, 0.0, 0.0],  # FR
                [-1.0, -self.b, -0.5 * self.ts_r, 0.0, 0.0, rr_p, rr_m],  # RL
                [-1.0, -self.b, +0.5 * self.ts_r, 0.0, 0.0, rr_m, rr_p],  # RR
            ],
            dtype=float,
        )
        # Relative axle roll rows: dphi_f = phi - (z_uFL - z_uFR)/T_f; dphi_r = phi - (z_uRL - z_uRR)/T_r
        self.b_arb_f = np.array([0.0, 0.0, 1.0, -1.0 / self.T_f, +1.0 / self.T_f, 0.0, 0.0], dtype=float)
        self.b_arb_r = np.array([0.0, 0.0, 1.0, 0.0, 0.0, -1.0 / self.T_r, +1.0 / self.T_r], dtype=float)

        kw_f, cw_f = corner_wheel_rate_linear(cfg.front_suspension)
        kw_r, cw_r = corner_wheel_rate_linear(cfg.rear_suspension)
        self.kw_vec = np.array([kw_f, kw_f, kw_r, kw_r], dtype=float)
        self.cw_vec = np.array([cw_f, cw_f, cw_r, cw_r], dtype=float)
        self.kt_vec = np.array(
            [cfg.front_tire.k_vertical, cfg.front_tire.k_vertical, cfg.rear_tire.k_vertical, cfg.rear_tire.k_vertical],
            dtype=float,
        )
        self.ct_vec = np.array(
            [cfg.front_tire.c_vertical, cfg.front_tire.c_vertical, cfg.rear_tire.c_vertical, cfg.rear_tire.c_vertical],
            dtype=float,
        )
        self.fz_static_corners = np.array(
            [
                0.5 * self.props["F_zf_static"],
                0.5 * self.props["F_zf_static"],
                0.5 * self.props["F_zr_static"],
                0.5 * self.props["F_zr_static"],
            ],
            dtype=float,
        )

    @property
    def state_names(self) -> Tuple[str, ...]:
        return (
            "z_s", "theta", "phi", "z_uFL", "z_uFR", "z_uRL", "z_uRR",
            "v_s", "omega_y", "omega_x", "v_uFL", "v_uFR", "v_uRL", "v_uRR",
        )

    def linear_matrices(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return symmetric positive-definite 7x7 (M, C, K) matrices guaranteed by virtual work."""
        M = np.diag([self.m_s, self.I_yy, self.I_xx, self.m_uf_c, self.m_uf_c, self.m_ur_c, self.m_ur_c])
        K = (
            self.B_susp.T @ np.diag(self.kw_vec) @ self.B_susp
            + self.cfg.front_suspension.anti_roll_bar_k * np.outer(self.b_arb_f, self.b_arb_f)
            + self.cfg.rear_suspension.anti_roll_bar_k * np.outer(self.b_arb_r, self.b_arb_r)
        )
        C = self.B_susp.T @ np.diag(self.cw_vec) @ self.B_susp
        for i in range(4):
            K[3 + i, 3 + i] += self.kt_vec[i]
            C[3 + i, 3 + i] += self.ct_vec[i]
        return M, C, K

    def modal_frequencies_hz(self) -> np.ndarray:
        M, _, K = self.linear_matrices()
        w2, _ = eigh(K, M)
        return np.sqrt(np.maximum(w2, 0.0)) / (2.0 * np.pi)

    def frequency_response_matrix(self, freqs_hz: np.ndarray) -> np.ndarray:
        """Compute H(f) of shape (N_f, 7, 4) mapping 4 corner road elevations [z_rFL, z_rFR, z_rRL, z_rRR] -> q."""
        f = np.asarray(freqs_hz, dtype=float)
        w = 2.0 * np.pi * f
        M, C, K = self.linear_matrices()
        H = np.zeros((len(f), 7, 4), dtype=complex)
        for k, wi in enumerate(w):
            dyn = -(wi ** 2) * M + 1j * wi * C + K
            rhs = np.zeros((7, 4), dtype=complex)
            for i in range(4):
                rhs[3 + i, i] = self.kt_vec[i] + 1j * wi * self.ct_vec[i]
            H[k] = np.linalg.solve(dyn, rhs)
        return H

    def frequency_domain_rms_iso8608(
        self,
        road_class: str = "C",
        speed_mps: Optional[float] = None,
        two_track_decorrelation: bool = True,
        f_min: float = 0.08,
        f_max: float = 50.0,
        n_freq: int = 2000,
    ) -> Dict[str, float]:
        """Exact L1 spectral matrix integration S_q(f) = H(f) * S_road(f) * H(f)^H over 4 correlated wheels."""
        v = self.speed_mps if speed_mps is None else float(speed_mps)
        freqs = np.linspace(f_min, f_max, n_freq)
        w = 2.0 * np.pi * freqs
        gz = iso8608_psd_temporal(freqs, v, road_class=road_class)
        H = self.frequency_response_matrix(freqs)

        n_spat = freqs / max(v, 0.1)
        t_mean = 0.5 * (self.T_f + self.T_r)
        coh = np.exp(-0.8 * np.pi * n_spat * t_mean) if two_track_decorrelation else np.ones_like(freqs)
        delay = np.exp(-1j * w * (self.L / max(v, 0.1)))

        psd_acc_cg = np.zeros_like(freqs)
        psd_pitch = np.zeros_like(freqs)
        psd_roll = np.zeros_like(freqs)
        psd_sws_fl = np.zeros_like(freqs)
        psd_fz_fl = np.zeros_like(freqs)

        b_fl = self.B_susp[0]
        for k in range(len(freqs)):
            c_lr = coh[k]
            d = delay[k]
            dc = np.conj(d)
            # 4x4 road cross-spectral matrix for [FL, FR, RL, RR]
            # Note: rear sees z_r(t - L/V) => Z_rear = exp(-i*w*L/V) Z_front, so E[Z_front Z_rear*] = exp(+i*w*L/V) G_z
            S_base = np.array(
                [
                    [1.0, c_lr, dc, c_lr * dc],
                    [c_lr, 1.0, c_lr * dc, dc],
                    [d, c_lr * d, 1.0, c_lr],
                    [c_lr * d, d, c_lr, 1.0],
                ],
                dtype=complex,
            ) * gz[k]
            Hk = H[k]
            Sq = Hk @ S_base @ Hk.conj().T

            psd_acc_cg[k] = (w[k] ** 4) * np.real(Sq[0, 0])
            psd_pitch[k] = np.real(Sq[1, 1])
            psd_roll[k] = np.real(Sq[2, 2])
            psd_sws_fl[k] = np.real(b_fl @ Sq @ b_fl)

            # Tire deflection z_uFL - z_rFL => row vector (e_3 @ Hk - e_0^T)
            h_td_fl = Hk[3, :] - np.array([1.0, 0.0, 0.0, 0.0])
            kt_c = self.kt_vec[0] + 1j * w[k] * self.ct_vec[0]
            psd_fz_fl[k] = (np.abs(kt_c) ** 2) * np.real(h_td_fl @ S_base @ h_td_fl.conj())

        return {
            "rms_cg_acc_mps2": float(np.sqrt(np.trapezoid(psd_acc_cg, freqs))),
            "rms_pitch_deg": float(np.degrees(np.sqrt(np.trapezoid(psd_pitch, freqs)))),
            "rms_roll_deg": float(np.degrees(np.sqrt(np.trapezoid(psd_roll, freqs)))),
            "rms_jounce_fl_m": float(np.sqrt(np.trapezoid(psd_sws_fl, freqs))),
            "rms_dyn_tire_load_fl_n": float(np.sqrt(np.trapezoid(psd_fz_fl, freqs))),
        }

    def _eval_4corner_road(self, t: float | np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (z_r, v_r) each of shape (..., 4) ordered [FL, FR, RL, RR]."""
        t_arr = np.asarray(t, dtype=float)
        scalar = t_arr.ndim == 0
        if self.road is None:
            shape = (4,) if scalar else (len(t_arr), 4)
            return np.zeros(shape, dtype=float), np.zeros(shape, dtype=float)

        zl_f, zr_f, vzl_f, vzr_f = self.road.eval_temporal(t_arr, self.speed_mps, 0.0)
        zl_r, zr_r, vzl_r, vzr_r = self.road.eval_temporal(t_arr, self.speed_mps, -self.L)
        if scalar:
            zr = np.array([float(zl_f), float(zr_f), float(zl_r), float(zr_r)], dtype=float)
            vr = np.array([float(vzl_f), float(vzr_f), float(vzl_r), float(vzr_r)], dtype=float)
        else:
            zr = np.column_stack([zl_f, zr_f, zl_r, zr_r])
            vr = np.column_stack([vzl_f, vzr_f, vzl_r, vzr_r])
        return zr, vr

    def _generalized_forces(self, q: np.ndarray, qd: np.ndarray, zr: np.ndarray, vr: np.ndarray):
        """Vectorized evaluation for single state (7,) or batch (N, 7)."""
        jounce = q @ self.B_susp.T
        jounce_vel = qd @ self.B_susp.T

        if self.nonlinear:
            if q.ndim == 1:
                f_susp = np.array(
                    [
                        float(corner_suspension_wheel_force(jounce[0], jounce_vel[0], self.cfg.front_suspension)),
                        float(corner_suspension_wheel_force(jounce[1], jounce_vel[1], self.cfg.front_suspension)),
                        float(corner_suspension_wheel_force(jounce[2], jounce_vel[2], self.cfg.rear_suspension)),
                        float(corner_suspension_wheel_force(jounce[3], jounce_vel[3], self.cfg.rear_suspension)),
                    ],
                    dtype=float,
                )
            else:
                f_fl = corner_suspension_wheel_force(jounce[:, 0], jounce_vel[:, 0], self.cfg.front_suspension)
                f_fr = corner_suspension_wheel_force(jounce[:, 1], jounce_vel[:, 1], self.cfg.front_suspension)
                f_rl = corner_suspension_wheel_force(jounce[:, 2], jounce_vel[:, 2], self.cfg.rear_suspension)
                f_rr = corner_suspension_wheel_force(jounce[:, 3], jounce_vel[:, 3], self.cfg.rear_suspension)
                f_susp = np.column_stack([f_fl, f_fr, f_rl, f_rr])
        else:
            f_susp = jounce * self.kw_vec + jounce_vel * self.cw_vec

        # Virtual work maps suspension forces f_susp back to generalized forces: Q_susp = - B_susp^T @ f_susp
        # Check sign: j = B_susp @ q => potential U increases with j => Q = -dU/dq = -B_susp^T @ f_susp!
        # Let's check heave row 0 of B_susp = -1: -(-1)*f_susp = +f_susp upward on body when j = z_u - z_s > 0! Exact!
        q_gen = -(f_susp @ self.B_susp)

        # Anti-roll bar generalized forces
        dphi_f = q @ self.b_arb_f
        dphi_r = q @ self.b_arb_r
        if q.ndim == 1:
            q_gen = q_gen - self.cfg.front_suspension.anti_roll_bar_k * dphi_f * self.b_arb_f
            q_gen = q_gen - self.cfg.rear_suspension.anti_roll_bar_k * dphi_r * self.b_arb_r
        else:
            q_gen = q_gen - self.cfg.front_suspension.anti_roll_bar_k * np.outer(dphi_f, self.b_arb_f)
            q_gen = q_gen - self.cfg.rear_suspension.anti_roll_bar_k * np.outer(dphi_r, self.b_arb_r)

        # Tire ground contact forces at 4 corners
        zu = q[..., 3:7]
        vu = qd[..., 3:7]
        comp_dyn = zr - zu
        vel_dyn = vr - vu

        if self.nonlinear:
            delta_st = self.fz_static_corners / self.kt_vec
            if q.ndim == 1:
                fz_tot = np.array(
                    [
                        float(tire_vertical_force(delta_st[0] + comp_dyn[0], vel_dyn[0], self.cfg.front_tire, True)),
                        float(tire_vertical_force(delta_st[1] + comp_dyn[1], vel_dyn[1], self.cfg.front_tire, True)),
                        float(tire_vertical_force(delta_st[2] + comp_dyn[2], vel_dyn[2], self.cfg.rear_tire, True)),
                        float(tire_vertical_force(delta_st[3] + comp_dyn[3], vel_dyn[3], self.cfg.rear_tire, True)),
                    ],
                    dtype=float,
                )
            else:
                fz_tot = np.column_stack(
                    [
                        tire_vertical_force(delta_st[0] + comp_dyn[:, 0], vel_dyn[:, 0], self.cfg.front_tire, True),
                        tire_vertical_force(delta_st[1] + comp_dyn[:, 1], vel_dyn[:, 1], self.cfg.front_tire, True),
                        tire_vertical_force(delta_st[2] + comp_dyn[:, 2], vel_dyn[:, 2], self.cfg.rear_tire, True),
                        tire_vertical_force(delta_st[3] + comp_dyn[:, 3], vel_dyn[:, 3], self.cfg.rear_tire, True),
                    ]
                )
            f_tire_dyn = fz_tot - self.fz_static_corners
        else:
            f_tire_dyn = comp_dyn * self.kt_vec + vel_dyn * self.ct_vec
            fz_tot = f_tire_dyn + self.fz_static_corners

        q_gen[..., 3:7] += f_tire_dyn
        return q_gen, jounce, f_susp, fz_tot

    def rhs(self, t: float, x: np.ndarray) -> np.ndarray:
        q = x[:7]
        qd = x[7:]
        zr, vr = self._eval_4corner_road(t)
        q_gen, *_ = self._generalized_forces(q, qd, zr, vr)
        m_diag = np.array([self.m_s, self.I_yy, self.I_xx, self.m_uf_c, self.m_uf_c, self.m_ur_c, self.m_ur_c], dtype=float)
        qdd = q_gen / m_diag
        return np.concatenate([qd, qdd])

    def total_mechanical_energy(self, states: np.ndarray) -> np.ndarray:
        M, _, K = self.linear_matrices()
        q = states[:, :7]
        qd = states[:, 7:]
        return 0.5 * np.einsum("ni,ij,nj->n", qd, M, qd) + 0.5 * np.einsum("ni,ij,nj->n", q, K, q)

    def compute_outputs(self, t: np.ndarray, states: np.ndarray) -> Dict[str, np.ndarray]:
        q = states[:, :7]
        qd = states[:, 7:]
        zr, vr = self._eval_4corner_road(t)
        q_gen, jounce, f_susp, fz_tot = self._generalized_forces(q, qd, zr, vr)
        m_diag = np.array([self.m_s, self.I_yy, self.I_xx, self.m_uf_c, self.m_uf_c, self.m_ur_c, self.m_ur_c], dtype=float)
        qdd = q_gen / m_diag

        out: Dict[str, np.ndarray] = {
            "a_s": qdd[:, 0],
            "pitch_deg": np.degrees(q[:, 1]),
            "roll_deg": np.degrees(q[:, 2]),
            "pitch_acc": qdd[:, 1],
            "roll_acc": qdd[:, 2],
        }
        for idx, c in enumerate(CORNERS):
            out[f"z_r_{c}"] = zr[:, idx]
            out[f"jounce_{c}"] = jounce[:, idx]
            out[f"F_susp_{c}"] = f_susp[:, idx]
            out[f"F_z_{c}"] = fz_tot[:, idx]
            out[f"liftoff_{c}"] = (fz_tot[:, idx] <= 1e-6).astype(float)
        return out
