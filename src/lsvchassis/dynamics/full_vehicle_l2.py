"""Model 6b: Unified Coupled 14-DOF Nonlinear Full-Vehicle Model (L2 "High-Fidelity" Reference Simulator).

Integrates 14 mechanical degrees of freedom (24 first-order ODE state variables):
  Planar chassis (3 DOFs, 6 states)  : X, Y, psi, u (=V_x), v (=V_y), r (=dpsi/dt)
  Sprung vertical/attitude (3 DOFs)  : z_s, theta (pitch), phi (roll), v_s, omega_y, omega_x
  4 unsprung vertical corners (4 DOFs): z_uFL, z_uFR, z_uRL, z_uRR, v_uFL..v_uRR
  4 wheel rotational spins (4 DOFs)  : omega_FL, omega_FR, omega_RL, omega_RR

Couplings captured from first principles:
  1. 3D terrain / 2-track road profile excitation z_{r,i}(s_i) -> unilateral tire normal loads F_{z,i} >= 0.
  2. Longitudinal acceleration a_x -> braking dive / acceleration squat pitch moment + axle load transfer.
  3. Lateral acceleration a_y -> sprung roll moment about roll axis + non-rolling kinematic roll-center
     lateral load transfer + gravitational overturning moment m_s * g * h' * sin(phi).
  4. Instantaneous corner normal loads F_{z,i} -> combined-slip Pacejka Magic Formula / Dugoff planar forces
     (hard road) OR Bekker-Wong / Janosi-Hanamoto deformable soil sinkage, compaction drag, and shear thrust!
  5. Ackermann front-wheel steering, RWD/FWD/4WD drive torque split, and front/rear brake proportioning.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple
import math
import numpy as np

from lsvchassis.data.provenance import Provenance
from lsvchassis.dynamics.base import CORNERS, DynamicsModel, GRAVITY
from lsvchassis.dynamics.parameters import VehicleConfig
from lsvchassis.dynamics.planar_handling import ackermann_wheel_steers
from lsvchassis.dynamics.road import RoadProfile
from lsvchassis.dynamics.suspension import corner_suspension_wheel_force, corner_wheel_rate_linear
from lsvchassis.dynamics.terramechanics import evaluate_soft_soil_wheel
from lsvchassis.dynamics.tire import compute_wheel_slips, dugoff_forces, magic_formula_forces, tire_vertical_force


@dataclass
class DriverControls:
    """Open-loop or speed-regulated driver control callbacks."""

    steer_rad_fn: Callable[[float], float] = lambda t: 0.0
    drive_torque_total_nm_fn: Callable[[float], float] = lambda t: 0.0
    brake_torque_total_nm_fn: Callable[[float], float] = lambda t: 0.0
    target_speed_mps: Optional[float] = None   # if set, proportional speed-hold controller adds drive torque
    speed_kp: float = 280.0                    # [N*m / (m/s)]


class FullVehicle14DOFL2(DynamicsModel):
    """Coupled 14-DOF nonlinear full-vehicle dynamics simulator (Provenance.SIM_L2)."""

    model_name = "FullVehicle_14DOF_L2"
    provenance = Provenance.SIM_L2

    def __init__(
        self,
        cfg: VehicleConfig,
        load_fraction: float = 0.5,
        road: Optional[RoadProfile] = None,
        controls: Optional[DriverControls] = None,
        tire_model: str = "magic_formula",   # 'magic_formula' or 'dugoff'
        surface_mu_scale: float = 1.0,
        grade_rad: float = 0.0,
    ) -> None:
        self.cfg = cfg
        self.load_fraction = float(load_fraction)
        self.props = cfg.with_load_fraction(load_fraction)
        self.road = road
        self.controls = controls or DriverControls()
        self.tire_model = tire_model
        self.surface_mu_scale = float(surface_mu_scale)
        self.grade_rad = float(grade_rad)

        self.m_tot = self.props["m_total"]
        self.m_s = self.props["m_sprung"]
        self.I_xx = self.props["I_xx"]
        self.I_yy = self.props["I_yy"]
        self.I_zz = self.props["I_zz"]
        self.a = self.props["a"]
        self.b = self.props["b"]
        self.a_tot = self.props["a_total"]
        self.b_tot = self.props["b_total"]
        self.L = cfg.wheelbase
        self.T_f = cfg.track_front
        self.T_r = cfg.track_rear
        self.h_cg = self.props["h_cg"]
        self.h_s = self.props["h_sprung"]

        self.h_rc_f = cfg.front_suspension.roll_center_height
        self.h_rc_r = cfg.rear_suspension.roll_center_height
        self.h_rc = (self.h_rc_f * self.b + self.h_rc_r * self.a) / self.L
        self.h_roll_arm = max(0.02, self.h_s - self.h_rc)
        self.h_pitch_arm = max(0.05, self.h_s - 0.5 * (self.h_rc_f + self.h_rc_r))

        self.m_uf_c = cfg.front_suspension.unsprung_mass_corner
        self.m_ur_c = cfg.rear_suspension.unsprung_mass_corner
        self.ts_f = cfg.front_suspension.spring_track if cfg.front_suspension.topology == "solid_axle" else self.T_f
        self.ts_r = cfg.rear_suspension.spring_track if cfg.rear_suspension.topology == "solid_axle" else self.T_r

        rf_p = 0.5 * (1.0 + self.ts_f / self.T_f)
        rf_m = 0.5 * (1.0 - self.ts_f / self.T_f)
        rr_p = 0.5 * (1.0 + self.ts_r / self.T_r)
        rr_m = 0.5 * (1.0 - self.ts_r / self.T_r)

        self.B_susp = np.array(
            [
                [-1.0, +self.a, -0.5 * self.ts_f, rf_p, rf_m, 0.0, 0.0],
                [-1.0, +self.a, +0.5 * self.ts_f, rf_m, rf_p, 0.0, 0.0],
                [-1.0, -self.b, -0.5 * self.ts_r, 0.0, 0.0, rr_p, rr_m],
                [-1.0, -self.b, +0.5 * self.ts_r, 0.0, 0.0, rr_m, rr_p],
            ],
            dtype=float,
        )
        self.b_arb_f = np.array([0.0, 0.0, 1.0, -1.0 / self.T_f, +1.0 / self.T_f, 0.0, 0.0], dtype=float)
        self.b_arb_r = np.array([0.0, 0.0, 1.0, 0.0, 0.0, -1.0 / self.T_r, +1.0 / self.T_r], dtype=float)

        self.fz_static_corners = np.array(
            [
                0.5 * self.props["F_zf_static"],
                0.5 * self.props["F_zf_static"],
                0.5 * self.props["F_zr_static"],
                0.5 * self.props["F_zr_static"],
            ],
            dtype=float,
        )
        self.kt_vec = np.array(
            [cfg.front_tire.k_vertical, cfg.front_tire.k_vertical, cfg.rear_tire.k_vertical, cfg.rear_tire.k_vertical],
            dtype=float,
        )
        self.r_unloaded = np.array(
            [
                cfg.front_tire.unloaded_radius,
                cfg.front_tire.unloaded_radius,
                cfg.rear_tire.unloaded_radius,
                cfg.rear_tire.unloaded_radius,
            ],
            dtype=float,
        )
        self.iw_vec = np.array(
            [
                cfg.front_tire.wheel_inertia,
                cfg.front_tire.wheel_inertia,
                cfg.rear_tire.wheel_inertia,
                cfg.rear_tire.wheel_inertia,
            ],
            dtype=float,
        )
        # Corner (x, y) offsets from total CG in ISO 8855 vehicle body coordinates
        self.corner_xy = np.array(
            [
                [+self.a_tot, +0.5 * self.T_f],  # FL
                [+self.a_tot, -0.5 * self.T_f],  # FR
                [-self.b_tot, +0.5 * self.T_r],  # RL
                [-self.b_tot, -0.5 * self.T_r],  # RR
            ],
            dtype=float,
        )
        _, _ = corner_wheel_rate_linear(cfg.front_suspension)

    @property
    def state_names(self) -> Tuple[str, ...]:
        return (
            "X", "Y", "psi", "u", "v", "r",
            "z_s", "theta", "phi", "z_uFL", "z_uFR", "z_uRL", "z_uRR",
            "v_s", "omega_y", "omega_x", "v_uFL", "v_uFR", "v_uRL", "v_uRR",
            "omega_wFL", "omega_wFR", "omega_wRL", "omega_wRR",
        )

    def initial_state(self, speed_mps: float) -> np.ndarray:
        """Equilibrium rolling initial state at forward velocity speed_mps [m/s]."""
        x0 = np.zeros(24, dtype=float)
        x0[3] = float(speed_mps)
        # Initial effective rolling radii under static vertical loads
        delta_st = self.fz_static_corners / self.kt_vec
        r_eff = np.maximum(0.08, self.r_unloaded - 0.33 * delta_st)
        x0[20:24] = float(speed_mps) / r_eff
        return x0

    def _eval_road_at_corners(self, s_cg: float, u_vel: float) -> Tuple[np.ndarray, np.ndarray]:
        if self.road is None:
            return np.zeros(4, dtype=float), np.zeros(4, dtype=float)
        zl_f, zr_f, sl_f, sr_f = self.road.eval_spatial(s_cg + self.a_tot)
        zl_r, zr_r, sl_r, sr_r = self.road.eval_spatial(s_cg - self.b_tot)
        zr = np.array([float(zl_f), float(zr_f), float(zl_r), float(zr_r)], dtype=float)
        vr = np.array([float(sl_f), float(sr_f), float(sl_r), float(sr_r)], dtype=float) * u_vel
        return zr, vr

    def _evaluate_step(self, t: float, x: np.ndarray):
        X_pos, Y_pos, psi, u, v, r = (float(x[i]) for i in range(6))
        q = x[6:13]
        qd = x[13:20]
        omega_w = x[20:24]

        # 1. Road excitation at 4 corners along path coordinate (approximated by X_pos along track)
        zr, vr = self._eval_road_at_corners(X_pos, u)

        # 2. Vertical suspension & tire normal loads F_z
        jounce = self.B_susp @ q
        jounce_vel = self.B_susp @ qd
        f_susp = np.array(
            [
                float(corner_suspension_wheel_force(jounce[0], jounce_vel[0], self.cfg.front_suspension)),
                float(corner_suspension_wheel_force(jounce[1], jounce_vel[1], self.cfg.front_suspension)),
                float(corner_suspension_wheel_force(jounce[2], jounce_vel[2], self.cfg.rear_suspension)),
                float(corner_suspension_wheel_force(jounce[3], jounce_vel[3], self.cfg.rear_suspension)),
            ],
            dtype=float,
        )

        zu = q[3:7]
        vu = qd[3:7]
        comp_dyn = zr - zu
        vel_dyn = vr - vu
        delta_st = self.fz_static_corners / self.kt_vec
        tires = (self.cfg.front_tire, self.cfg.front_tire, self.cfg.rear_tire, self.cfg.rear_tire)

        # Preliminary tire normal load from vertical compression
        fz_vert = np.array(
            [float(tire_vertical_force(delta_st[i] + comp_dyn[i], vel_dyn[i], tires[i], True)) for i in range(4)],
            dtype=float,
        )

        # 3. Driver controls & wheel steering angles
        delta_c = float(self.controls.steer_rad_fn(t))
        d_fl, d_fr = ackermann_wheel_steers(delta_c, self.L, self.T_f)
        steers = np.array([d_fl, d_fr, 0.0, 0.0], dtype=float)

        t_drive = float(self.controls.drive_torque_total_nm_fn(t))
        t_brake = max(0.0, float(self.controls.brake_torque_total_nm_fn(t)))
        if self.controls.target_speed_mps is not None and t_brake <= 1e-3:
            t_drive += self.controls.speed_kp * (self.controls.target_speed_mps - u)

        # Split drive and brake torques to 4 wheels
        df = self.cfg.drive_bias_front
        drive_corners = np.array([0.5 * df, 0.5 * df, 0.5 * (1.0 - df), 0.5 * (1.0 - df)], dtype=float) * t_drive
        bf = self.cfg.brake_bias_front
        brake_corners = np.array([0.5 * bf, 0.5 * bf, 0.5 * (1.0 - bf), 0.5 * (1.0 - bf)], dtype=float) * t_brake

        # 4. Wheel-plane velocities, slips, and planar tire/soil forces
        r_eff = np.maximum(0.08, self.r_unloaded - 0.33 * np.maximum(0.0, delta_st + comp_dyn))
        fx_body = np.zeros(4, dtype=float)
        fy_body = np.zeros(4, dtype=float)
        fx_wheel = np.zeros(4, dtype=float)
        fy_wheel = np.zeros(4, dtype=float)
        sinkages = np.zeros(4, dtype=float)
        kappas = np.zeros(4, dtype=float)
        alphas = np.zeros(4, dtype=float)

        for i in range(4):
            cx, cy = self.corner_xy[i]
            vx_b = u - r * cy
            vy_b = v + r * cx
            cd, sd = math.cos(steers[i]), math.sin(steers[i])
            vx_w = vx_b * cd + vy_b * sd
            vy_w = -vx_b * sd + vy_b * cd

            kap_arr, alp_arr = compute_wheel_slips(vx_w, vy_w, omega_w[i], r_eff[i])
            kap, alp = float(kap_arr), float(alp_arr)
            kappas[i], alphas[i] = kap, alp

            if self.cfg.soil.is_deformable:
                res_s = evaluate_soft_soil_wheel(fz_vert[i], kap, alp, tires[i], self.cfg.soil)
                # Net longitudinal force acting forward on axle = drawbar pull when moving forward;
                # gross_thrust acts at tire tread (opposes wheel spin), compaction drag acts on wheel hub!
                sgn_v = math.tanh(vx_w / 0.15)
                fx_tread = res_s.gross_thrust_n
                fx_hub = res_s.gross_thrust_n - sgn_v * res_s.total_resistance_n
                fy_w = res_s.lateral_force_n
                sinkages[i] = res_s.sinkage_m
                fx_wheel[i] = fx_tread
                fx_net_w = fx_hub
            else:
                if self.tire_model == "dugoff":
                    fx_arr, fy_arr = dugoff_forces(kap, alp, fz_vert[i], tires[i], self.surface_mu_scale)
                else:
                    fx_arr, fy_arr = magic_formula_forces(kap, alp, fz_vert[i], tires[i], self.surface_mu_scale)
                fx_tread = float(fx_arr)
                fy_w = float(fy_arr)
                # Rolling resistance acts opposing forward wheel hub translation
                f_rr = tires[i].rolling_resistance_c0 * fz_vert[i] * math.tanh(vx_w / 0.15)
                fx_wheel[i] = fx_tread
                fx_net_w = fx_tread - f_rr

            fy_wheel[i] = fy_w
            fx_body[i] = fx_net_w * cd - fy_w * sd
            fy_body[i] = fx_net_w * sd + fy_w * cd

        # 5. Planar chassis equations of motion (including modest aero drag + grade resistance)
        rho_cda = 0.5 * 1.225 * 0.75 * 1.6  # representative open/canopy LSV drag area ~1.2 m^2
        f_aero = rho_cda * u * abs(u)
        f_grade = self.m_tot * GRAVITY * math.sin(self.grade_rad)

        sum_fx = float(np.sum(fx_body)) - f_aero - f_grade
        sum_fy = float(np.sum(fy_body))
        ax_cg = sum_fx / self.m_tot
        ay_cg = sum_fy / self.m_tot

        u_dot = ax_cg + v * r
        v_dot = ay_cg - u * r
        mz = float(np.sum(self.corner_xy[:, 0] * fy_body - self.corner_xy[:, 1] * fx_body))
        r_dot = mz / self.I_zz

        # 6. Coupled vertical-pitch-roll generalized forces (including inertial pitch/roll moments & kinematic RC transfer!)
        q_gen = -(self.B_susp.T @ f_susp)
        dphi_f = float(self.b_arb_f @ q)
        dphi_r = float(self.b_arb_r @ q)
        q_gen -= self.cfg.front_suspension.anti_roll_bar_k * dphi_f * self.b_arb_f
        q_gen -= self.cfg.rear_suspension.anti_roll_bar_k * dphi_r * self.b_arb_r

        # Inertial braking dive / acceleration squat moment on sprung pitch (+theta = nose down => -m_s * ax * h_pitch)
        phi_val = float(q[2])
        q_gen[1] += -self.m_s * ax_cg * self.h_pitch_arm
        # Inertial lateral roll moment + gravity overturning moment on sprung roll (+phi = right side down in left turn ay > 0)
        q_gen[2] += self.m_s * ay_cg * self.h_roll_arm * math.cos(phi_val) + self.m_s * GRAVITY * self.h_roll_arm * math.sin(phi_val)

        # Direct non-rolling kinematic roll-center lateral forces transmitted straight into unsprung axle tires
        dfz_rc_f = (self.m_s * (self.b / self.L) * self.h_rc_f + 2.0 * self.m_uf_c * self.r_unloaded[0]) * ay_cg / self.T_f
        dfz_rc_r = (self.m_s * (self.a / self.L) * self.h_rc_r + 2.0 * self.m_ur_c * self.r_unloaded[2]) * ay_cg / self.T_r
        rc_unsprung = np.array([-dfz_rc_f, +dfz_rc_f, -dfz_rc_r, +dfz_rc_r], dtype=float)

        f_tire_dyn = fz_vert - self.fz_static_corners
        # Notice: in left turn ay > 0, kinematic roll-center force pushes DOWN on right unsprung corner (-z_u => compresses right tire!),
        # so force added to unsprung mass +z_u equation is -rc_unsprung, causing right wheel to compress until fz_vert balances +rc_unsprung!
        q_gen[3:7] += f_tire_dyn - rc_unsprung

        m_vert = np.array(
            [
                self.m_s,
                self.I_yy,
                self.I_xx + self.m_s * (self.h_roll_arm ** 2),
                self.m_uf_c,
                self.m_uf_c,
                self.m_ur_c,
                self.m_ur_c,
            ],
            dtype=float,
        )
        qdd = q_gen / m_vert

        # 7. Wheel rotational dynamics: I_w * d(omega)/dt = T_drive - T_brake * sign(omega) - R_eff * F_x_tread
        t_brk_eff = brake_corners * np.tanh(omega_w / 0.25)
        omega_w_dot = (drive_corners - t_brk_eff - r_eff * fx_wheel) / self.iw_vec

        # Global pose kinematics
        cp, sp = math.cos(psi), math.sin(psi)
        X_dot = u * cp - v * sp
        Y_dot = u * sp + v * cp

        dx = np.concatenate(
            [
                np.array([X_dot, Y_dot, r, u_dot, v_dot, r_dot], dtype=float),
                qd,
                qdd,
                omega_w_dot,
            ]
        )
        aux = {
            "ax": ax_cg,
            "ay": ay_cg,
            "delta_c": delta_c,
            "fz": fz_vert,
            "fx_body": fx_body,
            "fy_body": fy_body,
            "jounce": jounce,
            "kappas": kappas,
            "alphas": alphas,
            "sinkages": sinkages,
            "a_s": float(qdd[0]),
        }
        return dx, aux

    def rhs(self, t: float, x: np.ndarray) -> np.ndarray:
        dx, _ = self._evaluate_step(t, x)
        return dx

    def compute_outputs(self, t: np.ndarray, states: np.ndarray) -> Dict[str, np.ndarray]:
        n = len(t)
        ax = np.empty(n)
        ay = np.empty(n)
        a_s = np.empty(n)
        delta = np.empty(n)
        fz = np.empty((n, 4))
        fx = np.empty((n, 4))
        fy = np.empty((n, 4))
        jounce = np.empty((n, 4))
        kappas = np.empty((n, 4))
        alphas = np.empty((n, 4))
        sink = np.empty((n, 4))

        for k in range(n):
            _, aux = self._evaluate_step(float(t[k]), states[k])
            ax[k] = aux["ax"]
            ay[k] = aux["ay"]
            a_s[k] = aux["a_s"]
            delta[k] = aux["delta_c"]
            fz[k] = aux["fz"]
            fx[k] = aux["fx_body"]
            fy[k] = aux["fy_body"]
            jounce[k] = aux["jounce"]
            kappas[k] = aux["kappas"]
            alphas[k] = aux["alphas"]
            sink[k] = aux["sinkages"]

        fz_l = fz[:, 0] + fz[:, 2]
        fz_r = fz[:, 1] + fz[:, 3]
        ltr = (fz_r - fz_l) / np.maximum(fz_l + fz_r, 1.0)

        out: Dict[str, np.ndarray] = {
            "speed_mps": np.hypot(states[:, 3], states[:, 4]),
            "a_x": ax,
            "a_y": ay,
            "a_s": a_s,
            "steer_deg": np.degrees(delta),
            "yaw_rate_degps": np.degrees(states[:, 5]),
            "sideslip_deg": np.degrees(np.arctan2(states[:, 4], np.maximum(np.abs(states[:, 3]), 0.2))),
            "pitch_deg": np.degrees(states[:, 7]),
            "roll_deg": np.degrees(states[:, 8]),
            "LTR": ltr,
            "abs_LTR": np.abs(ltr),
        }
        for i, c in enumerate(CORNERS):
            out[f"F_z_{c}"] = fz[:, i]
            out[f"F_x_{c}"] = fx[:, i]
            out[f"F_y_{c}"] = fy[:, i]
            out[f"jounce_{c}"] = jounce[:, i]
            out[f"kappa_{c}"] = kappas[:, i]
            out[f"alpha_deg_{c}"] = np.degrees(alphas[:, i])
            out[f"sinkage_{c}"] = sink[:, i]
            out[f"liftoff_{c}"] = (fz[:, i] <= 1e-6).astype(float)
        return out
