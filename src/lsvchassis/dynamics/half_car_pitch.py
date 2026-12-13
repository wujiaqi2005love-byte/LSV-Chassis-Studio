"""Model 3: 4-DOF Half-Car Pitch-Bounce Vertical Dynamics Model (L1 Frequency Domain & L2 Nonlinear).

Coordinate system (ISO 8855):
  z_s   : sprung CG vertical displacement (+up) [m]
  theta : pitch angle about +y (+nose down) [rad]
    => front body attachment: z_{s,f} = z_s - a * theta
    => rear  body attachment: z_{s,r} = z_s + b * theta
  z_uf, z_ur : front and rear axle unsprung displacements (+up) [m]

Captures:
  - Olley Dynamic Index DI = I_yy / (m_s * a * b) and coupled bounce-pitch eigenmodes / oscillation centers
  - Wheelbase time-delay filtering z_{rr}(t) = z_{rf}(t - L / V) (phase factor exp(-i*omega*L/V) in L1)
  - Nonlinear L2 axle forces (progressive/leaf springs, asymmetric dampers, bump stops, unilateral axle lift-off)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import math
import numpy as np
from scipy.linalg import eigh

from lsvchassis.data.provenance import Provenance
from lsvchassis.dynamics.base import DynamicsModel, GRAVITY
from lsvchassis.dynamics.parameters import VehicleConfig
from lsvchassis.dynamics.road import RoadProfile, iso8608_psd_temporal
from lsvchassis.dynamics.suspension import corner_suspension_wheel_force, corner_wheel_rate_linear
from lsvchassis.dynamics.tire import tire_vertical_force


@dataclass
class HalfCarModalSummary:
    dynamic_index: float
    coupling_stiffness_n: float   # K_r * b - K_f * a (zero when statically decoupled)
    f_front_uncoupled_hz: float
    f_rear_uncoupled_hz: float
    coupled_freqs_hz: Tuple[float, ...]
    oscillation_centers_x_m: Tuple[float, float]  # node locations relative to CG (+forward)


class HalfCarPitchModel(DynamicsModel):
    """4-DOF half-car bounce + pitch + front/rear unsprung dynamics model (full vehicle symmetry plane, 2 wheels per axle)."""

    model_name = "HalfCarPitch_4DOF"

    def __init__(
        self,
        cfg: VehicleConfig,
        load_fraction: float = 0.5,
        nonlinear: bool = True,
        road: Optional[RoadProfile] = None,
        speed_mps: Optional[float] = None,
    ) -> None:
        self.cfg = cfg
        self.load_fraction = float(load_fraction)
        self.props = cfg.with_load_fraction(load_fraction)
        self.nonlinear = bool(nonlinear)
        self.provenance = Provenance.SIM_L2 if nonlinear else Provenance.SIM_L1
        self.road = road
        self.speed_mps = (0.75 * cfg.max_speed_kmh / 3.6) if speed_mps is None else float(speed_mps)

        self.m_s = self.props["m_sprung"]
        self.I_yy = self.props["I_yy"]
        self.m_uf = self.props["m_uf"]
        self.m_ur = self.props["m_ur"]
        self.a = self.props["a"]
        self.b = self.props["b"]
        self.L = cfg.wheelbase

        kw_f, cw_f = corner_wheel_rate_linear(cfg.front_suspension)
        kw_r, cw_r = corner_wheel_rate_linear(cfg.rear_suspension)
        # Axle totals = 2 corners per axle
        self.K_sf = 2.0 * kw_f
        self.C_sf = 2.0 * cw_f
        self.K_sr = 2.0 * kw_r
        self.C_sr = 2.0 * cw_r
        self.K_tf = 2.0 * cfg.front_tire.k_vertical
        self.K_tr = 2.0 * cfg.rear_tire.k_vertical
        self.C_tf = 2.0 * cfg.front_tire.c_vertical
        self.C_tr = 2.0 * cfg.rear_tire.c_vertical

    @property
    def state_names(self) -> Tuple[str, ...]:
        return ("z_s", "v_s", "theta", "omega_y", "z_uf", "v_uf", "z_ur", "v_ur")

    def linear_matrices(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (M, C, K, B_road_disp) for q = [z_s, theta, z_uf, z_ur]^T."""
        M = np.diag([self.m_s, self.I_yy, self.m_uf, self.m_ur])
        # Kinematic projection: jounce_f = z_uf - (z_s - a*theta), jounce_r = z_ur - (z_s + b*theta)
        bf = np.array([-1.0, self.a, 1.0, 0.0])
        br = np.array([-1.0, -self.b, 0.0, 1.0])
        et_f = np.array([0.0, 0.0, 1.0, 0.0])
        et_r = np.array([0.0, 0.0, 0.0, 1.0])

        K = (
            self.K_sf * np.outer(bf, bf)
            + self.K_sr * np.outer(br, br)
            + self.K_tf * np.outer(et_f, et_f)
            + self.K_tr * np.outer(et_r, et_r)
        )
        C = (
            self.C_sf * np.outer(bf, bf)
            + self.C_sr * np.outer(br, br)
            + self.C_tf * np.outer(et_f, et_f)
            + self.C_tr * np.outer(et_r, et_r)
        )
        B_r = np.array(
            [
                [0.0, 0.0],
                [0.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
            ],
            dtype=float,
        )
        return M, C, K, B_r

    def modal_summary(self) -> HalfCarModalSummary:
        di = self.I_yy / (self.m_s * self.a * self.b)
        kr_f = (self.K_sf * self.K_tf) / (self.K_sf + self.K_tf)
        kr_r = (self.K_sr * self.K_tr) / (self.K_sr + self.K_tr)

        ms_f = self.m_s * (self.b / self.L)
        ms_r = self.m_s * (self.a / self.L)
        ff = math.sqrt(kr_f / ms_f) / (2.0 * math.pi)
        fr = math.sqrt(kr_r / ms_r) / (2.0 * math.pi)

        # 2-DOF sprung bounce-pitch modal analysis (using ride rates)
        M2 = np.diag([self.m_s, self.I_yy])
        K2 = np.array(
            [
                [kr_f + kr_r, kr_r * self.b - kr_f * self.a],
                [kr_r * self.b - kr_f * self.a, kr_f * (self.a ** 2) + kr_r * (self.b ** 2)],
            ]
        )
        w2_2, vecs2 = eigh(K2, M2)
        nodes = []
        for k in range(2):
            z_mode, th_mode = vecs2[0, k], vecs2[1, k]
            # z(x) = z_mode - x * th_mode = 0  =>  x_node = z_mode / th_mode (+forward from CG)
            nodes.append(float(z_mode / th_mode) if abs(th_mode) > 1e-10 else float("inf"))

        M, _, K, _ = self.linear_matrices()
        w2_4, _ = eigh(K, M)
        freqs4 = tuple(float(math.sqrt(max(v, 0.0)) / (2.0 * math.pi)) for v in w2_4)
        _ = w2_2
        return HalfCarModalSummary(
            dynamic_index=di,
            coupling_stiffness_n=float(kr_r * self.b - kr_f * self.a),
            f_front_uncoupled_hz=ff,
            f_rear_uncoupled_hz=fr,
            coupled_freqs_hz=freqs4,
            oscillation_centers_x_m=(nodes[0], nodes[1]),
        )

    def frequency_response(self, freqs_hz: np.ndarray, speed_mps: Optional[float] = None) -> Dict[str, np.ndarray]:
        """Exact L1 matrix FRF including wheelbase delay z_rr(f) = exp(-i*2*pi*f*L/V) * z_rf(f)."""
        v = self.speed_mps if speed_mps is None else float(speed_mps)
        f = np.asarray(freqs_hz, dtype=float)
        w = 2.0 * np.pi * f
        M, C, K, _ = self.linear_matrices()

        delay = np.exp(-1j * w * (self.L / max(v, 0.1)))
        n = len(f)
        H_q = np.zeros((n, 4), dtype=complex)
        for idx, wi in enumerate(w):
            dyn = -(wi ** 2) * M + 1j * wi * C + K
            rhs = np.array(
                [
                    0.0,
                    0.0,
                    self.K_tf + 1j * wi * self.C_tf,
                    (self.K_tr + 1j * wi * self.C_tr) * delay[idx],
                ],
                dtype=complex,
            )
            H_q[idx] = np.linalg.solve(dyn, rhs)

        return {
            "freqs_hz": f,
            "H_zs": H_q[:, 0],
            "H_theta": H_q[:, 1],
            "H_zuf": H_q[:, 2],
            "H_zur": H_q[:, 3],
            "H_acc_cg": -(w ** 2) * H_q[:, 0],
            "H_pitch_acc": -(w ** 2) * H_q[:, 1],
        }

    def frequency_domain_rms_iso8608(
        self,
        road_class: str = "C",
        speed_mps: Optional[float] = None,
        f_min: float = 0.05,
        f_max: float = 60.0,
        n_freq: int = 6000,
    ) -> Dict[str, float]:
        v = self.speed_mps if speed_mps is None else float(speed_mps)
        freqs = np.linspace(f_min, f_max, n_freq)
        gz = iso8608_psd_temporal(freqs, v, road_class=road_class)
        frf = self.frequency_response(freqs, speed_mps=v)
        return {
            "rms_cg_acc_mps2": float(np.sqrt(np.trapezoid(np.abs(frf["H_acc_cg"]) ** 2 * gz, freqs))),
            "rms_pitch_deg": float(np.degrees(np.sqrt(np.trapezoid(np.abs(frf["H_theta"]) ** 2 * gz, freqs)))),
            "rms_pitch_acc_radps2": float(np.sqrt(np.trapezoid(np.abs(frf["H_pitch_acc"]) ** 2 * gz, freqs))),
        }

    def _axle_forces(
        self,
        zs: float | np.ndarray,
        vs: float | np.ndarray,
        th: float | np.ndarray,
        wy: float | np.ndarray,
        zuf: float | np.ndarray,
        vuf: float | np.ndarray,
        zur: float | np.ndarray,
        vur: float | np.ndarray,
        zrf: float | np.ndarray,
        vrf: float | np.ndarray,
        zrr: float | np.ndarray,
        vrr: float | np.ndarray,
    ):
        zsf = zs - self.a * th
        vsf = vs - self.a * wy
        zsr = zs + self.b * th
        vsr = vs + self.b * wy

        jf, vjf = zuf - zsf, vuf - vsf
        jr, vjr = zur - zsr, vur - vsr

        if self.nonlinear:
            # 2 parallel corners per axle
            fs_f = 2.0 * corner_suspension_wheel_force(jf, vjf, self.cfg.front_suspension)
            fs_r = 2.0 * corner_suspension_wheel_force(jr, vjr, self.cfg.rear_suspension)

            fzf_st_c = 0.5 * self.props["F_zf_static"]
            fzr_st_c = 0.5 * self.props["F_zr_static"]
            df_st = fzf_st_c / self.cfg.front_tire.k_vertical
            dr_st = fzr_st_c / self.cfg.rear_tire.k_vertical

            fzf_tot = 2.0 * tire_vertical_force(df_st + (zrf - zuf), vrf - vuf, self.cfg.front_tire, allow_liftoff=True)
            fzr_tot = 2.0 * tire_vertical_force(dr_st + (zrr - zur), vrr - vur, self.cfg.rear_tire, allow_liftoff=True)
            ft_f = fzf_tot - self.props["F_zf_static"]
            ft_r = fzr_tot - self.props["F_zr_static"]
        else:
            fs_f = self.K_sf * jf + self.C_sf * vjf
            fs_r = self.K_sr * jr + self.C_sr * vjr
            ft_f = self.K_tf * (zrf - zuf) + self.C_tf * (vrf - vuf)
            ft_r = self.K_tr * (zrr - zur) + self.C_tr * (vrr - vur)

        return fs_f, fs_r, ft_f, ft_r

    def rhs(self, t: float, x: np.ndarray) -> np.ndarray:
        zs, vs, th, wy, zuf, vuf, zur, vur = (float(v) for v in x)
        if self.road is not None:
            zl_f, zr_f, vzl_f, vzr_f = self.road.eval_temporal(t, self.speed_mps, 0.0)
            zl_r, zr_r, vzl_r, vzr_r = self.road.eval_temporal(t, self.speed_mps, -self.L)
            zrf = 0.5 * float(zl_f + zr_f)
            vrf = 0.5 * float(vzl_f + vzr_f)
            zrr = 0.5 * float(zl_r + zr_r)
            vrr = 0.5 * float(vzl_r + vzr_r)
        else:
            zrf = vrf = zrr = vrr = 0.0

        fs_f, fs_r, ft_f, ft_r = self._axle_forces(zs, vs, th, wy, zuf, vuf, zur, vur, zrf, vrf, zrr, vrr)
        fsf, fsr, ftf, ftr = float(fs_f), float(fs_r), float(ft_f), float(ft_r)

        a_s = (fsf + fsr) / self.m_s
        alpha_y = (-self.a * fsf + self.b * fsr) / self.I_yy
        a_uf = (ftf - fsf) / self.m_uf
        a_ur = (ftr - fsr) / self.m_ur
        return np.array([vs, a_s, wy, alpha_y, vuf, a_uf, vur, a_ur], dtype=float)

    def total_mechanical_energy(self, states: np.ndarray) -> np.ndarray:
        """Mechanical energy [J] for zero-road undamped linear energy-conservation verification."""
        M, _, K, _ = self.linear_matrices()
        q = states[:, [0, 2, 4, 6]]
        qd = states[:, [1, 3, 5, 7]]
        ke = 0.5 * np.einsum("ni,ij,nj->n", qd, M, qd)
        pe = 0.5 * np.einsum("ni,ij,nj->n", q, K, q)
        return ke + pe

    def compute_outputs(self, t: np.ndarray, states: np.ndarray) -> Dict[str, np.ndarray]:
        zs, vs, th, wy, zuf, vuf, zur, vur = (states[:, i] for i in range(8))
        if self.road is not None:
            zl_f, zr_f, vzl_f, vzr_f = self.road.eval_temporal(t, self.speed_mps, 0.0)
            zl_r, zr_r, vzl_r, vzr_r = self.road.eval_temporal(t, self.speed_mps, -self.L)
            zrf, vrf = 0.5 * (zl_f + zr_f), 0.5 * (vzl_f + vzr_f)
            zrr, vrr = 0.5 * (zl_r + zr_r), 0.5 * (vzl_r + vzr_r)
        else:
            zrf = vrf = zrr = vrr = np.zeros_like(t)

        fs_f, fs_r, ft_f, ft_r = self._axle_forces(zs, vs, th, wy, zuf, vuf, zur, vur, zrf, vrf, zrr, vrr)
        return {
            "z_rf": zrf,
            "z_rr": zrr,
            "a_s": (fs_f + fs_r) / self.m_s,
            "pitch_deg": np.degrees(th),
            "pitch_acc": (-self.a * fs_f + self.b * fs_r) / self.I_yy,
            "jounce_front": zuf - (zs - self.a * th),
            "jounce_rear": zur - (zs + self.b * th),
            "F_zf_total": ft_f + self.props["F_zf_static"],
            "F_zr_total": ft_r + self.props["F_zr_static"],
        }
