"""R8 interactive multi-point payload, 3D angled multi-architecture suspension, and custom road physics engine.

Keeps frozen R1-R7 `src/` untouched while building directly on `VehicleConfig` and `SCENARIO_PROFILES`.
Supports:
  1. Arbitrary 3D multi-point payload placement (x, y, z, mass_kg) -> exact 3D CG shift, lateral eccentricity,
     parallel-axis inertia tensor updates (I_xx, I_yy, I_zz), asymmetric 4-corner static wheel loads,
     and static heave/pitch/roll equilibrium sag (with ECAS self-leveling for air suspension).
  2. 3D compound damper inclination geometry: lateral cant angle `angle_lat_deg` and longitudinal trail/caster
     angle `angle_long_deg`, with exact Euclidean 3D triangle strut kinematics delta_s(j) and MR(j).
  3. Four suspension architectures:
       - `passive_coil`   : Progressive coil spring + helper + bump stop + asymmetric digressive valve damper
       - `air_suspension` : Polytropic gas chamber air spring (P*V^gamma) + flared piston + ECAS auto-leveling
       - `semi_active_mr` : CDC / Magnetorheological semi-active skyhook-attitude damper with coil lag & passivity
       - `active_em`      : 4-quadrant linear electromagnetic actuator + modal skyhook/roll/pitch control & power/regen
  4. Rich proving-ground road presets and composable multi-segment custom 2-track roads with tire enveloping.
"""
from __future__ import annotations

import copy
import ctypes
from dataclasses import asdict, dataclass, field
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import os
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from lsvchassis.dynamics import VehicleConfig
from lsvchassis.dynamics.base import CORNERS, GRAVITY
from lsvchassis.dynamics.planar_handling import LinearBicycleModel, evaluate_axle_braking_balance
from lsvchassis.dynamics.road import ISO_8608_GD_N0, RoadProfile, generate_iso8608_profile
from lsvchassis.metrics.mobility_energy_cost import evaluate_component_cost
from lsvchassis.metrics.pareto import is_pareto_efficient
from lsvchassis.metrics.scenarios import SCENARIO_PROFILES
from lsvchassis.metrics.vibration import apply_iso2631_filter, evaluate_random_road_vibration

if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
    ROOT = Path(sys._MEIPASS)
else:
    ROOT = Path(__file__).resolve().parents[1]

PLATFORMS: Dict[str, str] = {
    "golf_cart": "高尔夫球车",
    "sightseeing": "景区观光车",
    "beach_buggy": "沙滩车",
    "offroad_single": "单人越野车",
}

ARCHITECTURES: Dict[str, Dict[str, Any]] = {
    "passive_coil": {
        "name": "传统螺旋弹簧 + 液压阀系减震",
        "short": "螺旋弹簧被动悬架",
        "cost_delta_usd": 0.0,
        "corner_mass_delta_kg": 0.0,
        "sprung_mass_delta_kg": 0.0,
    },
    "air_suspension": {
        "name": "闭式多变气囊空气悬架 (ECAS自动调平)",
        "short": "ECAS 空气悬架",
        "cost_delta_usd": 420.0,
        "corner_mass_delta_kg": 0.6,
        "sprung_mass_delta_kg": 14.0,  # compressor, tank, valve block
    },
    "semi_active_mr": {
        "name": "CDC 磁流变连续阻尼半主动悬架",
        "short": "CDC 磁流变悬架",
        "cost_delta_usd": 540.0,
        "corner_mass_delta_kg": 1.2,
        "sprung_mass_delta_kg": 4.5,   # ECU + height/accel sensors
    },
    "active_em": {
        "name": "48V 直线电机电磁主动悬架 (含能量馈能)",
        "short": "电磁主动悬架",
        "cost_delta_usd": 1180.0,
        "corner_mass_delta_kg": 3.2,
        "sprung_mass_delta_kg": 18.0,  # 48V supercap/inverter + ECU
    },
}

DEFAULT_LOAD_ZONES: Dict[str, List[Dict[str, Any]]] = {
    "golf_cart": [
        {"id": "driver", "name": "主驾乘员", "x": 0.78, "y": 0.24, "z": 0.86, "mass_kg": 78.0, "color": "#246bce"},
        {"id": "pass_f", "name": "副驾乘员", "x": 0.78, "y": -0.24, "z": 0.86, "mass_kg": 0.0, "color": "#3b82f6"},
        {"id": "cargo_r", "name": "后部球包/货箱", "x": 1.52, "y": -0.16, "z": 0.78, "mass_kg": 45.0, "color": "#d97706"},
        {"id": "battery", "name": "底盘电池组增重", "x": 0.96, "y": 0.0, "z": 0.38, "mass_kg": 0.0, "color": "#059669"},
    ],
    "sightseeing": [
        {"id": "driver", "name": "驾驶员", "x": 0.65, "y": 0.32, "z": 0.95, "mass_kg": 75.0, "color": "#246bce"},
        {"id": "row2_l", "name": "中排左侧乘员", "x": 1.45, "y": 0.34, "z": 0.95, "mass_kg": 140.0, "color": "#3b82f6"},
        {"id": "row2_r", "name": "中排右侧乘员", "x": 1.45, "y": -0.34, "z": 0.95, "mass_kg": 70.0, "color": "#6366f1"},
        {"id": "row3_r", "name": "后排及尾舱行李", "x": 2.38, "y": 0.12, "z": 0.92, "mass_kg": 165.0, "color": "#d97706"},
    ],
    "beach_buggy": [
        {"id": "driver", "name": "主驾车手", "x": 1.02, "y": 0.28, "z": 0.74, "mass_kg": 82.0, "color": "#246bce"},
        {"id": "codriver", "name": "领航员", "x": 1.02, "y": -0.28, "z": 0.74, "mass_kg": 0.0, "color": "#3b82f6"},
        {"id": "rear_rack", "name": "后备胎与救援箱", "x": 1.88, "y": 0.10, "z": 0.84, "mass_kg": 38.0, "color": "#d97706"},
    ],
    "offroad_single": [
        {"id": "driver", "name": "中置越野车手", "x": 1.18, "y": 0.0, "z": 0.66, "mass_kg": 85.0, "color": "#246bce"},
        {"id": "fuel_aux", "name": "副油箱/工具包", "x": 1.92, "y": -0.22, "z": 0.72, "mass_kg": 25.0, "color": "#d97706"},
    ],
}

ROAD_PRESETS: Dict[str, Dict[str, Any]] = {
    "proving_ground": {
        "name": "综合试车场复合挑战路",
        "desc": "D级粗糙铺装基底 + 连续双减速带 + 左右交错弹坑 + 高频搓板段 + 单侧路肩跌落",
        "iso_class": "D",
        "roughness_scale": 0.85,
        "length_m": 46.0,
        "speed_kmh": None,  # uses platform realistic proving speed
        "seed": 42,
        "features": [
            {"type": "bump", "s": 3.5, "height_mm": 62.0, "width_m": 0.52, "count": 2, "gap_m": 2.4, "side": "both"},
            {"type": "pothole", "s": 11.5, "height_mm": 72.0, "width_m": 0.68, "count": 3, "gap_m": 2.1, "side": "alt"},
            {"type": "washboard", "s": 20.5, "height_mm": 22.0, "width_m": 0.78, "length_m": 8.5, "phase_deg": 75.0, "side": "both"},
            {"type": "kerb", "s": 32.0, "height_mm": 68.0, "width_m": 4.2, "ramp_m": 0.14, "side": "left"},
        ],
    },
    "twist_moguls": {
        "name": "交叉轴扭曲弹坑路 (Twist Ditch)",
        "desc": "左右180°反相大起伏馒头包与深坑，极限考验侧倾刚度、减震器倾角行程与单轮离地",
        "iso_class": "C",
        "roughness_scale": 0.65,
        "length_m": 36.0,
        "speed_kmh": 14.0,
        "seed": 42,
        "features": [
            {"type": "twist", "s": 3.0, "height_mm": 88.0, "width_m": 2.6, "count": 5, "side": "alt"},
            {"type": "pothole", "s": 20.0, "height_mm": 78.0, "width_m": 0.85, "count": 2, "gap_m": 1.9, "side": "alt"},
        ],
    },
    "multi_bumps": {
        "name": "连续陡峭减速带群",
        "desc": "4道连续高耸减速带激发俯仰与垂向耦合谐振，检验触底缓冲与回弹抑制",
        "iso_class": "C",
        "roughness_scale": 0.5,
        "length_m": 32.0,
        "speed_kmh": 16.0,
        "seed": 42,
        "features": [
            {"type": "bump", "s": 3.0, "height_mm": 74.0, "width_m": 0.48, "count": 4, "gap_m": 2.35, "side": "both"},
            {"type": "bump", "s": 17.5, "height_mm": 85.0, "width_m": 0.60, "count": 1, "gap_m": 2.0, "side": "left"},
        ],
    },
    "pothole_assault": {
        "name": "破损沥青连续深坑冲击路",
        "desc": "D级破损路面叠加单侧与双侧陡边塌陷深坑，显著诱发车轮悬空与回弹冲击",
        "iso_class": "D",
        "roughness_scale": 1.0,
        "length_m": 38.0,
        "speed_kmh": 20.0,
        "seed": 108,
        "features": [
            {"type": "pothole", "s": 4.0, "height_mm": 82.0, "width_m": 0.62, "count": 1, "gap_m": 2.0, "side": "right"},
            {"type": "pothole", "s": 9.5, "height_mm": 92.0, "width_m": 0.74, "count": 2, "gap_m": 1.85, "side": "alt"},
            {"type": "pothole", "s": 18.0, "height_mm": 76.0, "width_m": 0.80, "count": 2, "gap_m": 2.6, "side": "both"},
            {"type": "bump", "s": 27.0, "height_mm": 58.0, "width_m": 0.55, "count": 1, "gap_m": 2.0, "side": "both"},
        ],
    },
    "belgian_washboard": {
        "name": "比利时石块 + 搓板高频共振路",
        "desc": "E级石块粗糙度叠加左右相位差高频搓板波，重点区分高速卸荷阀、CDC磁流变与电磁隔振",
        "iso_class": "E",
        "roughness_scale": 1.0,
        "length_m": 42.0,
        "speed_kmh": 22.0,
        "seed": 77,
        "features": [
            {"type": "washboard", "s": 3.5, "height_mm": 26.0, "width_m": 0.72, "length_m": 13.0, "phase_deg": 60.0, "side": "both"},
            {"type": "washboard", "s": 20.0, "height_mm": 32.0, "width_m": 1.15, "length_m": 12.0, "phase_deg": 140.0, "side": "both"},
        ],
    },
    "kerb_drop": {
        "name": "路肩斜上 + 双阶跌落冲击",
        "desc": "模拟园区/景区车辆单侧压上高路肩后再双侧阶梯跌落与坑洼复合冲击",
        "iso_class": "C",
        "roughness_scale": 0.75,
        "length_m": 34.0,
        "speed_kmh": 15.0,
        "seed": 42,
        "features": [
            {"type": "kerb", "s": 3.2, "height_mm": 78.0, "width_m": 5.5, "ramp_m": 0.12, "side": "right"},
            {"type": "kerb", "s": 13.0, "height_mm": 85.0, "width_m": 6.0, "ramp_m": 0.15, "side": "both"},
            {"type": "pothole", "s": 23.0, "height_mm": 68.0, "width_m": 0.65, "count": 1, "gap_m": 2.0, "side": "left"},
        ],
    },
    "offroad_whoops": {
        "name": "越野波浪飞坡 / 恶劣非铺装路",
        "desc": "E/F级荒野路况叠加大幅度沙丘波浪飞台与深坑，测试大行程渐进悬架与防触底极限",
        "iso_class": "E",
        "roughness_scale": 1.25,
        "length_m": 52.0,
        "speed_kmh": 28.0,
        "seed": 305,
        "features": [
            {"type": "jump", "s": 4.5, "height_mm": 135.0, "width_m": 2.8, "count": 2, "gap_m": 4.2, "side": "both"},
            {"type": "twist", "s": 18.5, "height_mm": 105.0, "width_m": 3.0, "count": 3, "side": "alt"},
            {"type": "washboard", "s": 31.0, "height_mm": 36.0, "width_m": 1.35, "length_m": 11.0, "phase_deg": 45.0, "side": "both"},
        ],
    },
}


@dataclass
class ExtendedChassisSpec:
    """Extended chassis design specification supporting 4 suspension architectures and 3D damper inclination."""

    arch_front: str = "passive_coil"
    arch_rear: str = "passive_coil"
    # 3D compound damper inclination angles [deg]
    angle_lat_front_deg: float = 12.0     # inward cant angle [0..45 deg]
    angle_long_front_deg: float = 4.0     # longitudinal caster/trail angle [-30..30 deg]
    angle_lat_rear_deg: float = 15.0
    angle_long_rear_deg: float = -6.0
    strut_length_front_m: float = 0.34
    strut_length_rear_m: float = 0.36
    # Air suspension parameters (when arch == 'air_suspension')
    air_volume_front_l: float = 2.2       # effective air chamber volume per corner [L]
    air_volume_rear_l: float = 2.6
    air_piston_area_cm2: float = 78.0     # effective rolling diaphragm area [cm^2]
    air_area_flare: float = 1.4           # d(A)/A0 per meter of compression [1/m]
    air_gamma: float = 1.35               # polytropic gas exponent
    air_auto_level: bool = True
    # Semi-active MR CDC parameters (when arch == 'semi_active_mr')
    mr_skyhook_gain: float = 2800.0       # skyhook body velocity gain [N*s/m]
    mr_roll_pitch_gain: float = 2200.0    # modal pitch/roll angular damping gain [N*s/m]
    mr_groundhook_gain: float = 420.0     # unsprung wheel-hop damping gain [N*s/m]
    mr_max_yield_force_n: float = 1650.0  # peak MR yield force at saturation current [N]
    mr_min_damping_ratio: float = 0.32    # off-state c_min / c_ls ratio
    # Active Electromagnetic parameters (when arch == 'active_em')
    em_skyhook_gain: float = 3800.0       # active modal skyhook gain [N*s/m]
    em_attitude_stiff: float = 11000.0    # active roll/pitch leveling stiffness [N/m equiv]
    em_attitude_damp: float = 3100.0      # active roll/pitch angular rate gain [N*s/m]
    em_max_force_n: float = 2400.0        # peak 4-quadrant actuator shaft force [N]
    em_motor_km_n_per_a: float = 78.0     # motor force constant K_m [N/A]
    em_coil_ohm: float = 0.55             # phase winding resistance [Ohm]


_CPP_KERNEL_SRC = r"""
#include <cmath>
#include <algorithm>

#ifdef _WIN32
#define LSV_EXPORT __declspec(dllexport)
#else
#define LSV_EXPORT
#endif

extern "C" {

struct AxleExt {
    int arch; // 0=passive_coil, 1=air_suspension, 2=semi_active_mr, 3=active_em
    double mr_arm, mr_prog, L_d0, d0x, d0y, d0z, cos_eff0;
    double k_lin, k_cub, k_help, h_gap, j_lim_s, r_lim_s, bs_k, bs_exp, fric_f, fric_v;
    double smooth, c_comp, vk_c, hr_c, c_reb, vk_r, hr_r;
    double kt, ct;
    // Air spring
    double air_V0, air_A0, air_flare, air_gamma;
    // MR / EM active controls
    double sky_g, att_stiff, att_damp, gnd_g, max_f, min_ratio, tau;
    double km, r_ohm;
};

struct SimParams {
    double B[4][7];
    double bar[2][7];
    double arb_k[2];
    double mass[7];
    double fz_static[4];
    double corner_x[4]; // +a, +a, -b, -b
    double corner_y[4]; // -Tf/2, +Tf/2, -Tr/2, +Tr/2 (B_susp sign convention: z_s_corner = z_s - x*theta + y_B*phi)
    double f_sprung_st[4];
    double sag_st[4];   // static suspension jounce offset [m]
    AxleExt ax[2];
};

static inline double softplus_c(double x, double s) {
    return std::fmax(x, 0.0) + s * std::log1p(std::exp(-std::fabs(x) / s));
}

static inline double digressive_damper(const AxleExt& a, double v) {
    double s = std::fmax(a.smooth, 1e-5);
    double u = std::fabs(v);
    double vk = (v >= 0.0) ? a.vk_c : a.vk_r;
    double c_ls = (v >= 0.0) ? a.c_comp : a.c_reb;
    double hr = (v >= 0.0) ? a.hr_c : a.hr_r;
    double u_low = u - softplus_c(u - vk, s) + softplus_c(-vk, s);
    double u_hi = std::fmax(0.0, u - u_low);
    double mag = c_ls * u_low + (c_ls * hr) * u_hi;
    return (v >= 0.0) ? mag : -mag;
}

static inline void strut_kinematics(const AxleExt& a, double j, double& delta_s, double& mr_inst) {
    // Exact 3D strut Euclidean triangle deformation + optional linkage rising-rate term
    double uz = a.d0z - a.mr_arm * j;
    double len = std::sqrt(a.d0x * a.d0x + a.d0y * a.d0y + uz * uz);
    len = std::fmax(0.06, len);
    double geom_delta = a.L_d0 - len;
    double link_prog = 0.5 * a.mr_arm * a.cos_eff0 * a.mr_prog * j * j;
    delta_s = geom_delta + link_prog;
    double dgeom_dj = a.mr_arm * (uz / len);
    double dprog_dj = a.mr_arm * a.cos_eff0 * a.mr_prog * j;
    mr_inst = std::fmax(0.12, dgeom_dj + dprog_dj);
}

static inline double elastic_spring_force(const AxleExt& a, double delta_s, double vel_s, double f_sprung_corner, double& p_bar_out) {
    double f = 0.0;
    p_bar_out = 1.01325;
    if (a.arch == 1) {
        // Polytropic air spring: P0 * A0 balances static corner sprung force along strut axis
        double mr0 = std::fmax(0.15, a.mr_arm * a.cos_eff0);
        double f_ax_st = std::fmax(50.0, f_sprung_corner / mr0);
        double p_atm = 101325.0;
        double pg0 = std::fmin(11.0e5, f_ax_st / std::fmax(a.air_A0, 1e-4));
        double p0 = p_atm + pg0;
        double eta = std::clamp((a.air_A0 * delta_s) / std::fmax(a.air_V0, 2e-4), -0.58, 0.72);
        double p_abs = p0 * std::pow(1.0 / (1.0 - eta), a.air_gamma);
        double area = a.air_A0 * std::clamp(1.0 + a.air_flare * delta_s, 0.65, 1.55);
        f = (p_abs - p_atm) * area - pg0 * a.air_A0;
        p_bar_out = p_abs * 1e-5;
    } else {
        f = a.k_lin * delta_s + a.k_cub * (delta_s * delta_s * delta_s);
        if (a.k_help > 0.0 && delta_s > a.h_gap) {
            f += a.k_help * (delta_s - a.h_gap);
        }
        if (a.fric_f > 0.0) {
            f += a.fric_f * std::tanh(vel_s / std::fmax(a.fric_v, 1e-5));
        }
    }
    // Bump stop & rebound stop relative to total stroke (including static sag offset!)
    if (delta_s > a.j_lim_s) {
        f += a.bs_k * std::pow(delta_s - a.j_lim_s, a.bs_exp);
    }
    if (-delta_s > a.r_lim_s) {
        f -= a.bs_k * std::pow(-delta_s - a.r_lim_s, a.bs_exp);
    }
    return f;
}

static void eval_rhs(
    const SimParams& p,
    const double* x,      // 18 states: q[0..6], qd[7..13], f_act[14..17]
    const double* r_in,   // zr[0..3], vr[4..7]
    double* dx,
    double* f_wheel_out,  // [4]
    double* fz_out,       // [4]
    double* aux_out,      // [4] : air pressure [bar] OR MR current [A] OR EM electrical power [W] OR damper force [N]
    double* mr_out        // [4]
) {
    const double* q = x;
    const double* qd = x + 7;
    const double* f_act = x + 14;
    double q_force[7] = {0,0,0,0,0,0,0};

    for (int i = 0; i < 4; ++i) {
        const AxleExt& a = p.ax[i / 2];
        double j_dyn = 0.0, vj = 0.0;
        for (int k = 0; k < 7; ++k) {
            j_dyn += p.B[i][k] * q[k];
            vj += p.B[i][k] * qd[k];
        }
        // Total wheel jounce from curb reference includes static sag offset (0 for auto-leveled air)
        double j_tot = j_dyn + p.sag_st[i];
        double ds_tot, mr_inst, ds_st, mr_st;
        strut_kinematics(a, j_tot, ds_tot, mr_inst);
        strut_kinematics(a, p.sag_st[i], ds_st, mr_st);
        double vel_s = mr_inst * vj;

        double p_bar = 1.0, p_bar0 = 1.0;
        double f_sp_tot = elastic_spring_force(a, ds_tot, vel_s, p.f_sprung_st[i], p_bar);
        double f_sp_0 = elastic_spring_force(a, ds_st, 0.0, p.f_sprung_st[i], p_bar0);
        double f_sp = f_sp_tot - f_sp_0;

        // Body corner vertical velocity v_{s,corner} = v_s - x_i * omega_y + y_B * omega_x
        // Recall B[i] = [-1, +a/-b, -/+ 0.5*ts, ...], so z_{s,corner} = z_s - B[i][1]*theta - B[i][2]*phi
        double vs_corner = qd[0] - p.B[i][1] * qd[1] - p.B[i][2] * qd[2];
        double vu_corner = qd[3 + i];

        double f_damp_or_act = 0.0;
        double target_act = 0.0;
        double aux_val = 0.0;

        if (a.arch == 0 || a.arch == 1) {
            f_damp_or_act = digressive_damper(a, vel_s);
            dx[14 + i] = -f_act[i] / 0.02;
            aux_val = (a.arch == 1) ? p_bar : (mr_inst * f_damp_or_act);
        } else if (a.arch == 2) {
            // Semi-active MR CDC: dissipative passivity bounds [f_min, f_max] in direction of vel_s
            double f_base = digressive_damper(a, vel_s);
            double f_min = a.min_ratio * f_base;
            double sgn = std::tanh(vel_s / 0.018);
            double f_max_mag = std::fabs(f_base) * 1.35 + a.max_f * std::fabs(sgn);
            // Desired force on body upward is +mr * f_d; to oppose vs_corner > 0 we want f_d < 0;
            // to damp wheel hop vu_corner > 0 (where wheel force is -f_wheel), we want +gnd_g * (vu_corner - vs_corner)
            double f_des_wheel = -a.sky_g * vs_corner
                                 + a.att_damp * (p.B[i][1] * qd[1] + p.B[i][2] * qd[2])
                                 + a.gnd_g * (vu_corner - vs_corner);
            double f_des_shaft = f_des_wheel / mr_inst;
            if (vel_s >= 0.0) {
                target_act = std::clamp(f_des_shaft, std::fmin(f_min, f_max_mag), f_max_mag);
            } else {
                target_act = std::clamp(f_des_shaft, -f_max_mag, std::fmax(f_min, -f_max_mag));
            }
            dx[14 + i] = (target_act - f_act[i]) / std::fmax(a.tau, 0.002);
            f_damp_or_act = f_act[i];
            double extra = std::fmax(0.0, std::fabs(f_damp_or_act) - std::fabs(f_min));
            aux_val = std::clamp(2.2 * extra / std::fmax(a.max_f, 100.0), 0.0, 2.5); // Coil current [A]
        } else {
            // 4-quadrant Active Electromagnetic suspension: modal skyhook + attitude leveling + relative wheel-hop damping
            double f_fail = 0.48 * digressive_damper(a, vel_s);
            double f_des_wheel = -a.sky_g * vs_corner
                                 + a.att_stiff * (p.B[i][1] * q[1] + p.B[i][2] * q[2])
                                 + a.att_damp * (p.B[i][1] * qd[1] + p.B[i][2] * qd[2]);
            target_act = std::clamp(f_des_wheel / mr_inst, -a.max_f, a.max_f);
            dx[14 + i] = (target_act - f_act[i]) / std::fmax(a.tau, 0.002);
            f_damp_or_act = f_fail + f_act[i];
            // Electrical power [W]: positive = battery draw, negative = regenerative harvesting
            // Actuator force f_act > 0 pushes body up & wheel down (opposes compression vel_s > 0 => absorbs energy when f_act*vel_s > 0!)
            double p_mech = -f_act[i] * vel_s;
            double current = f_act[i] / std::fmax(a.km, 10.0);
            double p_joule = current * current * a.r_ohm;
            aux_val = (p_mech >= 0.0) ? (p_mech / 0.86 + p_joule) : (0.65 * p_mech + p_joule);
        }

        double f_wheel = mr_inst * (f_sp + f_damp_or_act);
        f_wheel_out[i] = f_wheel;
        aux_out[i] = aux_val;
        mr_out[i] = mr_inst;

        for (int k = 0; k < 7; ++k) {
            q_force[k] -= p.B[i][k] * f_wheel;
        }

        double dt_static = p.fz_static[i] / a.kt;
        double comp = dt_static + (r_in[i] - q[3 + i]);
        double cvel = r_in[4 + i] - qd[3 + i];
        double fz = (comp > 0.0) ? std::fmax(0.0, a.kt * comp + a.ct * cvel) : 0.0;
        fz_out[i] = fz;
        q_force[3 + i] += (fz - p.fz_static[i]);
    }

    for (int ax = 0; ax < 2; ++ax) {
        double dphi = 0.0;
        for (int k = 0; k < 7; ++k) dphi += q[k] * p.bar[ax][k];
        for (int k = 0; k < 7; ++k) q_force[k] -= p.arb_k[ax] * dphi * p.bar[ax][k];
    }

    for (int k = 0; k < 7; ++k) {
        dx[k] = qd[k];
        dx[7 + k] = q_force[k] / p.mass[k];
    }
}

LSV_EXPORT void solve_studio_batch(
    const SimParams* params,
    const double* road_half, // shape (2*N-1, batch, 8)
    const double* time_grid, // shape (N,)
    double* out_states,      // shape (N, batch, 14)
    double* out_acc,         // shape (N, batch, 3) : a_heave, pitch_acc, roll_acc
    double* out_forces,      // shape (N, batch, 16): f_wheel[4], fz[4], aux[4], mr[4]
    int n_steps,
    int batch
) {
    for (int b = 0; b < batch; ++b) {
        const SimParams& p = params[b];
        double x[18] = {0};
        double tmp[18], k1[18], k2[18], k3[18], k4[18];
        double fw[4], fz[4], aux[4], mr[4];
        double fw_t[4], fz_t[4], aux_t[4], mr_t[4];

        for (int i = 0; i < n_steps; ++i) {
            const double* r0 = road_half + (2 * i) * (batch * 8) + b * 8;
            eval_rhs(p, x, r0, k1, fw, fz, aux, mr);

            double* st_row = out_states + (i * batch + b) * 14;
            for (int j = 0; j < 14; ++j) st_row[j] = x[j];

            double* acc_row = out_acc + (i * batch + b) * 3;
            acc_row[0] = k1[7];
            acc_row[1] = k1[8];
            acc_row[2] = k1[9];

            double* f_row = out_forces + (i * batch + b) * 16;
            for (int j = 0; j < 4; ++j) {
                f_row[j] = fw[j];
                f_row[4 + j] = fz[j];
                f_row[8 + j] = aux[j];
                f_row[12 + j] = mr[j];
            }

            if (i + 1 == n_steps) break;
            double h = time_grid[i + 1] - time_grid[i];
            const double* r_mid = road_half + (2 * i + 1) * (batch * 8) + b * 8;
            const double* r_nxt = road_half + (2 * i + 2) * (batch * 8) + b * 8;

            for (int j = 0; j < 18; ++j) tmp[j] = x[j] + 0.5 * h * k1[j];
            eval_rhs(p, tmp, r_mid, k2, fw_t, fz_t, aux_t, mr_t);

            for (int j = 0; j < 18; ++j) tmp[j] = x[j] + 0.5 * h * k2[j];
            eval_rhs(p, tmp, r_mid, k3, fw_t, fz_t, aux_t, mr_t);

            for (int j = 0; j < 18; ++j) tmp[j] = x[j] + h * k3[j];
            eval_rhs(p, tmp, r_nxt, k4, fw_t, fz_t, aux_t, mr_t);

            for (int j = 0; j < 18; ++j) {
                x[j] += (h / 6.0) * (k1[j] + 2.0 * k2[j] + 2.0 * k3[j] + k4[j]);
            }
        }
    }
}

} // extern "C"
"""


class _AxleExtC(ctypes.Structure):
    _fields_ = [
        ("arch", ctypes.c_int),
        ("mr_arm", ctypes.c_double),
        ("mr_prog", ctypes.c_double),
        ("L_d0", ctypes.c_double),
        ("d0x", ctypes.c_double),
        ("d0y", ctypes.c_double),
        ("d0z", ctypes.c_double),
        ("cos_eff0", ctypes.c_double),
        ("k_lin", ctypes.c_double),
        ("k_cub", ctypes.c_double),
        ("k_help", ctypes.c_double),
        ("h_gap", ctypes.c_double),
        ("j_lim_s", ctypes.c_double),
        ("r_lim_s", ctypes.c_double),
        ("bs_k", ctypes.c_double),
        ("bs_exp", ctypes.c_double),
        ("fric_f", ctypes.c_double),
        ("fric_v", ctypes.c_double),
        ("smooth", ctypes.c_double),
        ("c_comp", ctypes.c_double),
        ("vk_c", ctypes.c_double),
        ("hr_c", ctypes.c_double),
        ("c_reb", ctypes.c_double),
        ("vk_r", ctypes.c_double),
        ("hr_r", ctypes.c_double),
        ("kt", ctypes.c_double),
        ("ct", ctypes.c_double),
        ("air_V0", ctypes.c_double),
        ("air_A0", ctypes.c_double),
        ("air_flare", ctypes.c_double),
        ("air_gamma", ctypes.c_double),
        ("sky_g", ctypes.c_double),
        ("att_stiff", ctypes.c_double),
        ("att_damp", ctypes.c_double),
        ("gnd_g", ctypes.c_double),
        ("max_f", ctypes.c_double),
        ("min_ratio", ctypes.c_double),
        ("tau", ctypes.c_double),
        ("km", ctypes.c_double),
        ("r_ohm", ctypes.c_double),
    ]


class _SimParamsC(ctypes.Structure):
    _fields_ = [
        ("B", (ctypes.c_double * 7) * 4),
        ("bar", (ctypes.c_double * 7) * 2),
        ("arb_k", ctypes.c_double * 2),
        ("mass", ctypes.c_double * 7),
        ("fz_static", ctypes.c_double * 4),
        ("corner_x", ctypes.c_double * 4),
        ("corner_y", ctypes.c_double * 4),
        ("f_sprung_st", ctypes.c_double * 4),
        ("sag_st", ctypes.c_double * 4),
        ("ax", _AxleExtC * 2),
    ]


def _bind_kernel_lib(lib_path: Path):
    lib = ctypes.CDLL(str(lib_path))
    fn = lib.solve_studio_batch
    fn.argtypes = [
        ctypes.POINTER(_SimParamsC),
        np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
        ctypes.c_int,
        ctypes.c_int,
    ]
    fn.restype = None
    return fn


def compile_windows_or_native_library(target_path: Path) -> Path:
    """Ahead-of-time compile studio_solver (.dll on Windows, .so on Unix) for packaging."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="lsv_aot_") as tmp:
        src = Path(tmp) / "studio_solver.cpp"
        src.write_text(_CPP_KERNEL_SRC, encoding="utf-8")
        if os.name == "nt":
            cmd = ["g++", "-O3", "-std=c++17", "-shared", "-static-libgcc", "-static-libstdc++", "-static", str(src), "-o", str(target_path)]
        else:
            cmd = ["c++", "-x", "c++", "-O3", "-std=c++17", "-shared", "-fPIC", str(src), "-o", str(target_path)]
        subprocess.run(cmd, check=True)
    return target_path


@lru_cache(None)
def _compiled_studio_kernel():
    """Load precompiled solver (.dll/.so) or JIT-compile C++17 solver; returns None if no C++ compiler exists."""
    ext = ".dll" if os.name == "nt" else ".so"
    candidates = [
        Path(__file__).with_name("studio_solver" + ext),
        ROOT / "app" / ("studio_solver" + ext),
        ROOT / ("studio_solver" + ext),
    ]
    for cand in candidates:
        if cand.is_file():
            try:
                return _bind_kernel_lib(cand)
            except OSError:
                pass

    folder = Path(tempfile.mkdtemp(prefix="lsv_r8_"))
    src = folder / "studio_solver.cpp"
    so = folder / ("studio_solver" + ext)
    src.write_text(_CPP_KERNEL_SRC, encoding="utf-8")
    compilers = ["g++", "clang++", "c++"] if os.name == "nt" else ["c++", "clang++", "g++"]
    for cxx in compilers:
        try:
            flags = ["-O3", "-std=c++17", "-shared"]
            if os.name != "nt":
                flags = ["-x", "c++", *flags, "-fPIC"]
            subprocess.run([cxx, *flags, str(src), "-o", str(so)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return _bind_kernel_lib(so)
        except (FileNotFoundError, subprocess.CalledProcessError, OSError):
            continue
    return None


def _solve_studio_batch_numpy(
    c_params,
    road_half: np.ndarray,
    t: np.ndarray,
    out_states: np.ndarray,
    out_acc: np.ndarray,
    out_forces: np.ndarray,
    n_steps: int,
    batch: int,
) -> None:
    """Pure-NumPy vectorized batch RK4 fallback for Windows/machines without a C++ compiler installed."""
    B = np.zeros((batch, 4, 7), dtype=np.float64)
    bar = np.zeros((batch, 2, 7), dtype=np.float64)
    arb_k = np.zeros((batch, 2), dtype=np.float64)
    mass = np.zeros((batch, 7), dtype=np.float64)
    fz_st = np.zeros((batch, 4), dtype=np.float64)
    f_sp_st = np.zeros((batch, 4), dtype=np.float64)
    sag_st = np.zeros((batch, 4), dtype=np.float64)

    arch = np.zeros((batch, 4), dtype=np.int32)
    mr_arm = np.zeros((batch, 4))
    mr_prog = np.zeros((batch, 4))
    L_d0 = np.zeros((batch, 4))
    d0x = np.zeros((batch, 4))
    d0y = np.zeros((batch, 4))
    d0z = np.zeros((batch, 4))
    cos0 = np.zeros((batch, 4))
    k_lin = np.zeros((batch, 4))
    k_cub = np.zeros((batch, 4))
    k_help = np.zeros((batch, 4))
    h_gap = np.zeros((batch, 4))
    j_lim_s = np.zeros((batch, 4))
    r_lim_s = np.zeros((batch, 4))
    bs_k = np.zeros((batch, 4))
    bs_exp = np.zeros((batch, 4))
    fric_f = np.zeros((batch, 4))
    fric_v = np.zeros((batch, 4))
    smooth = np.zeros((batch, 4))
    c_comp = np.zeros((batch, 4))
    vk_c = np.zeros((batch, 4))
    hr_c = np.zeros((batch, 4))
    c_reb = np.zeros((batch, 4))
    vk_r = np.zeros((batch, 4))
    hr_r = np.zeros((batch, 4))
    kt = np.zeros((batch, 4))
    ct = np.zeros((batch, 4))
    air_V0 = np.zeros((batch, 4))
    air_A0 = np.zeros((batch, 4))
    air_flare = np.zeros((batch, 4))
    air_gamma = np.zeros((batch, 4))
    sky_g = np.zeros((batch, 4))
    att_stiff = np.zeros((batch, 4))
    att_damp = np.zeros((batch, 4))
    gnd_g = np.zeros((batch, 4))
    max_f = np.zeros((batch, 4))
    min_ratio = np.zeros((batch, 4))
    tau = np.zeros((batch, 4))
    km = np.zeros((batch, 4))
    r_ohm = np.zeros((batch, 4))

    for b in range(batch):
        pb = c_params[b]
        B[b] = np.ctypeslib.as_array(pb.B)
        bar[b] = np.ctypeslib.as_array(pb.bar)
        arb_k[b] = np.ctypeslib.as_array(pb.arb_k)
        mass[b] = np.ctypeslib.as_array(pb.mass)
        fz_st[b] = np.ctypeslib.as_array(pb.fz_static)
        f_sp_st[b] = np.ctypeslib.as_array(pb.f_sprung_st)
        sag_st[b] = np.ctypeslib.as_array(pb.sag_st)
        for c in range(4):
            ax = pb.ax[c // 2]
            arch[b, c] = ax.arch
            mr_arm[b, c] = ax.mr_arm
            mr_prog[b, c] = ax.mr_prog
            L_d0[b, c] = ax.L_d0
            d0x[b, c], d0y[b, c], d0z[b, c] = ax.d0x, ax.d0y, ax.d0z
            cos0[b, c] = ax.cos_eff0
            k_lin[b, c], k_cub[b, c], k_help[b, c], h_gap[b, c] = ax.k_lin, ax.k_cub, ax.k_help, ax.h_gap
            j_lim_s[b, c], r_lim_s[b, c], bs_k[b, c], bs_exp[b, c] = ax.j_lim_s, ax.r_lim_s, ax.bs_k, ax.bs_exp
            fric_f[b, c], fric_v[b, c] = ax.fric_f, max(ax.fric_v, 1e-5)
            smooth[b, c] = max(ax.smooth, 1e-5)
            c_comp[b, c], vk_c[b, c], hr_c[b, c] = ax.c_comp, ax.vk_c, ax.hr_c
            c_reb[b, c], vk_r[b, c], hr_r[b, c] = ax.c_reb, ax.vk_r, ax.hr_r
            kt[b, c], ct[b, c] = ax.kt, ax.ct
            air_V0[b, c], air_A0[b, c], air_flare[b, c], air_gamma[b, c] = ax.air_V0, ax.air_A0, ax.air_flare, ax.air_gamma
            sky_g[b, c], att_stiff[b, c], att_damp[b, c], gnd_g[b, c] = ax.sky_g, ax.att_stiff, ax.att_damp, ax.gnd_g
            max_f[b, c], min_ratio[b, c], tau[b, c] = ax.max_f, ax.min_ratio, max(ax.tau, 0.002)
            km[b, c], r_ohm[b, c] = max(ax.km, 10.0), ax.r_ohm

    def _sp(val, s):
        return np.maximum(val, 0.0) + s * np.log1p(np.exp(-np.abs(val) / s))

    def _digressive(v):
        u = np.abs(v)
        pos = v >= 0.0
        vk = np.where(pos, vk_c, vk_r)
        cls = np.where(pos, c_comp, c_reb)
        hr = np.where(pos, hr_c, hr_r)
        ulow = u - _sp(u - vk, smooth) + _sp(-vk, smooth)
        uhi = np.maximum(0.0, u - ulow)
        mag = cls * ulow + (cls * hr) * uhi
        return np.where(pos, mag, -mag)

    def _strut(j):
        uz = d0z - mr_arm * j
        ln = np.maximum(0.06, np.sqrt(d0x * d0x + d0y * d0y + uz * uz))
        ds = (L_d0 - ln) + 0.5 * mr_arm * cos0 * mr_prog * (j * j)
        mr = np.maximum(0.12, mr_arm * (uz / ln) + mr_arm * cos0 * mr_prog * j)
        return ds, mr

    def _spring(ds, vs):
        mr0 = np.maximum(0.15, mr_arm * cos0)
        pg0 = np.minimum(11.0e5, np.maximum(50.0, f_sp_st / mr0) / np.maximum(air_A0, 1e-4))
        p0 = 101325.0 + pg0
        eta = np.clip((air_A0 * ds) / np.maximum(air_V0, 2e-4), -0.58, 0.72)
        p_abs = p0 * np.power(1.0 / (1.0 - eta), air_gamma)
        area = air_A0 * np.clip(1.0 + air_flare * ds, 0.65, 1.55)
        f_air = (p_abs - 101325.0) * area - pg0 * air_A0
        f_coil = k_lin * ds + k_cub * (ds ** 3) + np.where(k_help > 0, k_help * np.maximum(0.0, ds - h_gap), 0.0)
        f_coil = f_coil + np.where(fric_f > 0, fric_f * np.tanh(vs / fric_v), 0.0)
        f = np.where(arch == 1, f_air, f_coil)
        f = f + np.where(ds > j_lim_s, bs_k * np.power(np.maximum(0.0, ds - j_lim_s), bs_exp), 0.0)
        f = f - np.where(-ds > r_lim_s, bs_k * np.power(np.maximum(0.0, -ds - r_lim_s), bs_exp), 0.0)
        return f, p_abs * 1e-5

    ds_st, _ = _strut(sag_st)
    f_sp_0, _ = _spring(ds_st, np.zeros_like(ds_st))
    dt_static = fz_st / kt
    B1 = B[:, :, 1]
    B2 = B[:, :, 2]

    def _rhs(x_st, r_in):
        q = x_st[:, :7]
        qd = x_st[:, 7:14]
        f_act = x_st[:, 14:18]
        j_dyn = np.einsum("bik,bk->bi", B, q)
        vj = np.einsum("bik,bk->bi", B, qd)
        ds_tot, mr_i = _strut(j_dyn + sag_st)
        vs = mr_i * vj
        f_sp_tot, p_bar = _spring(ds_tot, vs)
        f_sp = f_sp_tot - f_sp_0

        vs_corner = qd[:, 0:1] - B1 * qd[:, 1:2] - B2 * qd[:, 2:3]
        vu_corner = qd[:, 3:7]
        f_base = _digressive(vs)

        # Passive / Air
        df_act_01 = -f_act / 0.02
        aux_01 = np.where(arch == 1, p_bar, mr_i * f_base)

        # Semi-active MR
        f_min = min_ratio * f_base
        f_max_mag = np.abs(f_base) * 1.35 + max_f * np.abs(np.tanh(vs / 0.018))
        f_des_mr = (-sky_g * vs_corner + att_damp * (B1 * qd[:, 1:2] + B2 * qd[:, 2:3]) + gnd_g * (vu_corner - vs_corner)) / mr_i
        tgt_mr = np.where(vs >= 0.0, np.clip(f_des_mr, np.minimum(f_min, f_max_mag), f_max_mag), np.clip(f_des_mr, -f_max_mag, np.maximum(f_min, -f_max_mag)))
        df_act_2 = (tgt_mr - f_act) / tau
        aux_2 = np.clip(2.2 * np.maximum(0.0, np.abs(f_act) - np.abs(f_min)) / np.maximum(max_f, 100.0), 0.0, 2.5)

        # Active EM
        f_des_em = (-sky_g * vs_corner + att_stiff * (B1 * q[:, 1:2] + B2 * q[:, 2:3]) + att_damp * (B1 * qd[:, 1:2] + B2 * qd[:, 2:3])) / mr_i
        tgt_em = np.clip(f_des_em, -max_f, max_f)
        df_act_3 = (tgt_em - f_act) / tau
        f_em_tot = 0.48 * f_base + f_act
        p_mech = -f_act * vs
        p_joule = ((f_act / km) ** 2) * r_ohm
        aux_3 = np.where(p_mech >= 0.0, p_mech / 0.86 + p_joule, 0.65 * p_mech + p_joule)

        is_2 = arch == 2
        is_3 = arch == 3
        f_da = np.where(is_3, f_em_tot, np.where(is_2, f_act, f_base))
        df_act = np.where(is_3, df_act_3, np.where(is_2, df_act_2, df_act_01))
        aux = np.where(is_3, aux_3, np.where(is_2, aux_2, aux_01))

        f_wheel = mr_i * (f_sp + f_da)
        q_force = -np.einsum("bik,bi->bk", B, f_wheel)

        comp = dt_static + (r_in[:, 0:4] - q[:, 3:7])
        cvel = r_in[:, 4:8] - qd[:, 3:7]
        fz = np.where(comp > 0.0, np.maximum(0.0, kt * comp + ct * cvel), 0.0)
        q_force[:, 3:7] += fz - fz_st

        dphi = np.einsum("bak,bk->ba", bar, q)
        q_force -= np.einsum("ba,bak->bk", arb_k * dphi, bar)

        dx = np.empty_like(x_st)
        dx[:, :7] = qd
        dx[:, 7:14] = q_force / mass
        dx[:, 14:18] = df_act
        return dx, f_wheel, fz, aux, mr_i

    x = np.zeros((batch, 18), dtype=np.float64)
    for i in range(n_steps):
        k1, fw, fz, aux, mr_i = _rhs(x, road_half[2 * i])
        out_states[i] = x[:, :14]
        out_acc[i] = k1[:, 7:10]
        out_forces[i, :, 0:4] = fw
        out_forces[i, :, 4:8] = fz
        out_forces[i, :, 8:12] = aux
        out_forces[i, :, 12:16] = mr_i
        if i + 1 == n_steps:
            break
        h = float(t[i + 1] - t[i])
        rmid = road_half[2 * i + 1]
        k2, *_ = _rhs(x + 0.5 * h * k1, rmid)
        k3, *_ = _rhs(x + 0.5 * h * k2, rmid)
        k4, *_ = _rhs(x + h * k3, road_half[2 * i + 2])
        x = x + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


ARCH_CODES = {
    "passive_coil": 0,
    "air_suspension": 1,
    "semi_active_mr": 2,
    "active_em": 3,
}


def compute_3d_load_distribution(
    cfg: VehicleConfig,
    spec: ExtendedChassisSpec,
    loads: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute exact 3D mass, eccentric CG (x, y, z), parallel-axis inertias, and 4-corner static equilibrium."""
    af = ARCHITECTURES[spec.arch_front]
    ar = ARCHITECTURES[spec.arch_rear]

    m_uf_corner = cfg.front_suspension.unsprung_mass_corner + af["corner_mass_delta_kg"]
    m_ur_corner = cfg.rear_suspension.unsprung_mass_corner + ar["corner_mass_delta_kg"]
    m_uf = 2.0 * m_uf_corner
    m_ur = 2.0 * m_ur_corner
    m_u = m_uf + m_ur

    m_arch_sprung = 0.5 * (af["sprung_mass_delta_kg"] + ar["sprung_mass_delta_kg"])
    m_curb_base_sprung = max(40.0, cfg.curb_mass - 2.0 * (cfg.front_suspension.unsprung_mass_corner + cfg.rear_suspension.unsprung_mass_corner))
    m_s_curb = m_curb_base_sprung + m_arch_sprung
    m_curb_eff = m_s_curb + m_u

    # Extract curb sprung CG before adding user payloads
    x_u = (m_ur * cfg.wheelbase) / m_u
    z_u = (m_uf * cfg.front_tire.unloaded_radius + m_ur * cfg.rear_tire.unloaded_radius) / m_u
    a_s_curb = (cfg.curb_mass * cfg.cg_a_curb - (cfg.curb_mass - m_curb_base_sprung) * x_u) / m_curb_base_sprung
    a_s_curb = float(np.clip(a_s_curb, 0.12 * cfg.wheelbase, 0.88 * cfg.wheelbase))
    h_s_curb = (cfg.curb_mass * cfg.cg_h_curb - (cfg.curb_mass - m_curb_base_sprung) * z_u) / m_curb_base_sprung
    h_s_curb = max(0.22, float(h_s_curb))

    clean_loads: List[Dict[str, float]] = []
    m_payload = 0.0
    for item in loads:
        m_i = max(0.0, float(item.get("mass_kg", 0.0)))
        if m_i <= 0.0:
            continue
        x_i = float(np.clip(item.get("x", 0.5 * cfg.wheelbase), -0.35 * cfg.wheelbase, 1.35 * cfg.wheelbase))
        y_i = float(np.clip(item.get("y", 0.0), -0.65 * max(cfg.track_front, cfg.track_rear), 0.65 * max(cfg.track_front, cfg.track_rear)))
        z_i = float(np.clip(item.get("z", cfg.payload_cg_z), 0.18, 1.85))
        clean_loads.append({"x": x_i, "y": y_i, "z": z_i, "m": m_i})
        m_payload += m_i

    m_s = m_s_curb + m_payload
    m_tot = m_curb_eff + m_payload

    a_s = (m_s_curb * a_s_curb + sum(p["m"] * p["x"] for p in clean_loads)) / m_s
    b_s = cfg.wheelbase - a_s
    y_s = sum(p["m"] * p["y"] for p in clean_loads) / m_s
    h_s = (m_s_curb * h_s_curb + sum(p["m"] * p["z"] for p in clean_loads)) / m_s

    a_tot = (m_s * a_s + m_u * x_u) / m_tot
    b_tot = cfg.wheelbase - a_tot
    y_tot = (m_s * y_s) / m_tot
    h_tot = (m_s * h_s + m_u * z_u) / m_tot

    # Parallel-axis 3D moments of inertia around shifted sprung CG (a_s, y_s, h_s)
    iyy = cfg.iyy_curb + m_s_curb * ((a_s_curb - a_s) ** 2 + (h_s_curb - h_s) ** 2)
    ixx = cfg.ixx_curb + m_s_curb * (y_s ** 2 + (h_s_curb - h_s) ** 2)
    izz = cfg.izz_curb + m_curb_eff * ((cfg.cg_a_curb - a_tot) ** 2 + y_tot ** 2)
    for p in clean_loads:
        dx = p["x"] - a_s
        dy = p["y"] - y_s
        dz = p["z"] - h_s
        iyy += p["m"] * (dx * dx + dz * dz + 0.05)
        ixx += p["m"] * (dy * dy + dz * dz + 0.04)
        izz += p["m"] * ((p["x"] - a_tot) ** 2 + (p["y"] - y_tot) ** 2 + 0.05)

    # Effective linearized wheel rates including 3D compound damper inclination
    cos_f = math.cos(math.radians(spec.angle_lat_front_deg)) * math.cos(math.radians(spec.angle_long_front_deg))
    cos_r = math.cos(math.radians(spec.angle_lat_rear_deg)) * math.cos(math.radians(spec.angle_long_rear_deg))
    mr0_f = max(0.15, cfg.front_suspension.motion_ratio * cos_f)
    mr0_r = max(0.15, cfg.rear_suspension.motion_ratio * cos_r)

    # Axle static vertical forces (can handle slight overhang shifts safely)
    fz_f_tot = max(80.0, m_tot * GRAVITY * (b_tot / cfg.wheelbase))
    fz_r_tot = max(80.0, m_tot * GRAVITY * (a_tot / cfg.wheelbase))
    fs_f_sprung = max(40.0, fz_f_tot - m_uf * GRAVITY)
    fs_r_sprung = max(40.0, fz_r_tot - m_ur * GRAVITY)

    def _eff_kw(ax_cfg, arch: str, mr0: float, f_corner_sprung: float, vol_l: float, area_cm2: float) -> float:
        if arch == "air_suspension":
            v0 = max(0.4e-3, vol_l * 1e-3)
            a0 = max(15e-4, area_cm2 * 1e-4)
            pg0 = min(11.0e5, (f_corner_sprung / mr0) / a0)
            p0 = 101325.0 + pg0
            k_air = spec.air_gamma * p0 * (a0 ** 2) / v0
            return k_air * (mr0 ** 2)
        return ax_cfg.spring.k_linear * (mr0 ** 2)

    kw_f = _eff_kw(cfg.front_suspension, spec.arch_front, mr0_f, 0.5 * fs_f_sprung, spec.air_volume_front_l, spec.air_piston_area_cm2)
    kw_r = _eff_kw(cfg.rear_suspension, spec.arch_rear, mr0_r, 0.5 * fs_r_sprung, spec.air_volume_rear_l, spec.air_piston_area_cm2)

    ts_f = cfg.front_suspension.spring_track if cfg.front_suspension.topology == "solid_axle" else cfg.track_front
    ts_r = cfg.rear_suspension.spring_track if cfg.rear_suspension.topology == "solid_axle" else cfg.track_rear
    k_roll_f = 0.5 * kw_f * (ts_f ** 2) + cfg.front_suspension.anti_roll_bar_k
    k_roll_r = 0.5 * kw_r * (ts_r ** 2) + cfg.rear_suspension.anti_roll_bar_k
    lam_f = k_roll_f / max(k_roll_f + k_roll_r, 1.0)

    # Lateral eccentricity load transfer (+y = Left => FL and RL carry more load when y_tot > 0!)
    df_lat_f = lam_f * (m_tot * GRAVITY * y_tot) / max(cfg.track_front, 0.4)
    df_lat_r = (1.0 - lam_f) * (m_tot * GRAVITY * y_tot) / max(cfg.track_rear, 0.4)

    fz_corners = np.array(
        [
            max(25.0, 0.5 * fz_f_tot + df_lat_f),
            max(25.0, 0.5 * fz_f_tot - df_lat_f),
            max(25.0, 0.5 * fz_r_tot + df_lat_r),
            max(25.0, 0.5 * fz_r_tot - df_lat_r),
        ],
        dtype=float,
    )
    f_sprung_corners = np.maximum(
        20.0,
        fz_corners - np.array([m_uf_corner, m_uf_corner, m_ur_corner, m_ur_corner]) * GRAVITY,
    )

    # Curb baseline corner sprung forces for computing static sag relative to curb ride height
    fz_f_curb = m_curb_eff * GRAVITY * ((cfg.wheelbase - cfg.cg_a_curb) / cfg.wheelbase)
    fz_r_curb = m_curb_eff * GRAVITY * (cfg.cg_a_curb / cfg.wheelbase)
    f_sp_curb = np.array(
        [
            max(20.0, 0.5 * (fz_f_curb - m_uf * GRAVITY)),
            max(20.0, 0.5 * (fz_f_curb - m_uf * GRAVITY)),
            max(20.0, 0.5 * (fz_r_curb - m_ur * GRAVITY)),
            max(20.0, 0.5 * (fz_r_curb - m_ur * GRAVITY)),
        ],
        dtype=float,
    )

    # Static corner jounce sag [m] (+ = compression under added payload, reduced by preload; 0 for ECAS air!)
    sag_corners = np.zeros(4, dtype=float)
    for idx in range(4):
        is_rear = idx >= 2
        arch = spec.arch_rear if is_rear else spec.arch_front
        ax_c = cfg.rear_suspension if is_rear else cfg.front_suspension
        kw_c = kw_r if is_rear else kw_f
        if arch == "air_suspension" and spec.air_auto_level:
            sag_corners[idx] = 0.0
        else:
            df_c = f_sprung_corners[idx] - f_sp_curb[idx]
            preload_gain = 0.35 * (ax_c.spring.preload_deflection - 0.010)
            sag_corners[idx] = float(np.clip(df_c / max(kw_c, 500.0) - preload_gain, -0.025, 0.80 * ax_c.spring.jounce_travel))

    sag_f_mean = 0.5 * (sag_corners[0] + sag_corners[1])
    sag_r_mean = 0.5 * (sag_corners[2] + sag_corners[3])
    static_heave_m = 0.5 * (sag_f_mean + sag_r_mean)  # positive = downward sag
    static_pitch_deg = math.degrees((sag_f_mean - sag_r_mean) / max(cfg.wheelbase, 0.5))
    static_roll_f = (sag_corners[1] - sag_corners[0]) / max(cfg.track_front, 0.4)
    static_roll_r = (sag_corners[3] - sag_corners[2]) / max(cfg.track_rear, 0.4)
    static_roll_deg = math.degrees(0.5 * (static_roll_f + static_roll_r))

    # Sprung natural frequencies [Hz] at current load
    kr_f = (kw_f * cfg.front_tire.k_vertical) / max(kw_f + cfg.front_tire.k_vertical, 1.0)
    kr_r = (kw_r * cfg.rear_tire.k_vertical) / max(kw_r + cfg.rear_tire.k_vertical, 1.0)
    m_cf = max(15.0, 0.5 * fs_f_sprung / GRAVITY)
    m_cr = max(15.0, 0.5 * fs_r_sprung / GRAVITY)
    fn_front_hz = (1.0 / (2.0 * math.pi)) * math.sqrt(kr_f / m_cf)
    fn_rear_hz = (1.0 / (2.0 * math.pi)) * math.sqrt(kr_r / m_cr)

    # Effective SSF accounting for lateral CG eccentricity |y_tot|!
    t_eff = 0.5 * (cfg.track_front + cfg.track_rear)
    ssf_eff = max(0.15, (0.5 * t_eff - abs(y_tot)) / max(h_tot, 0.15))
    laden_clearance_mm = 1000.0 * max(0.02, cfg.ground_clearance_curb - max(sag_corners))

    return {
        "m_curb_eff": float(m_curb_eff),
        "m_payload": float(m_payload),
        "m_total": float(m_tot),
        "m_sprung": float(m_s),
        "m_uf_corner": float(m_uf_corner),
        "m_ur_corner": float(m_ur_corner),
        "a": float(a_s),
        "b": float(b_s),
        "y_s": float(y_s),
        "h_sprung": float(h_s),
        "a_total": float(a_tot),
        "b_total": float(b_tot),
        "y_total": float(y_tot),
        "h_cg": float(h_tot),
        "front_weight_pct": float(100.0 * fz_f_tot / (fz_f_tot + fz_r_tot)),
        "left_weight_pct": float(100.0 * (fz_corners[0] + fz_corners[2]) / float(np.sum(fz_corners))),
        "I_xx": float(ixx),
        "I_yy": float(iyy),
        "I_zz": float(izz),
        "fz_static_corners": fz_corners,
        "f_sprung_corners": f_sprung_corners,
        "sag_corners_m": sag_corners,
        "static_heave_mm": float(static_heave_m * 1000.0),
        "static_pitch_deg": float(static_pitch_deg),
        "static_roll_deg": float(static_roll_deg),
        "kw_front": float(kw_f),
        "kw_rear": float(kw_r),
        "mr0_front": float(mr0_f),
        "mr0_rear": float(mr0_r),
        "fn_front_hz": float(fn_front_hz),
        "fn_rear_hz": float(fn_rear_hz),
        "ssf_eff": float(ssf_eff),
        "laden_clearance_mm": float(laden_clearance_mm),
        "roll_stiffness_front_share": float(lam_f),
    }


def estimate_extended_cost_usd(cfg: VehicleConfig, spec: ExtendedChassisSpec) -> Dict[str, float]:
    """Compute parametric BOM cost including suspension architecture & inclined mounting hardware."""
    base_cost = evaluate_component_cost(cfg)
    arch_f = ARCHITECTURES[spec.arch_front]["cost_delta_usd"] * 0.5
    arch_r = ARCHITECTURES[spec.arch_rear]["cost_delta_usd"] * 0.5
    # High-angle clevis/spherical bearing mount hardware premium beyond 18 deg
    ang_f = max(0.0, math.hypot(spec.angle_lat_front_deg, spec.angle_long_front_deg) - 18.0) * 1.1
    ang_r = max(0.0, math.hypot(spec.angle_lat_rear_deg, spec.angle_long_rear_deg) - 18.0) * 1.1
    extra = round(arch_f + arch_r + ang_f + ang_r, 2)
    total = round(base_cost.total_chassis_bom_cost_usd + extra, 2)
    return {
        "base_bom_usd": base_cost.total_chassis_bom_cost_usd,
        "architecture_delta_usd": extra,
        "total_usd": total,
        "springs_usd": base_cost.springs_cost_usd,
        "dampers_usd": base_cost.dampers_cost_usd,
        "tires_usd": base_cost.tires_wheels_cost_usd,
        "arb_usd": base_cost.anti_roll_bars_cost_usd,
        "structure_usd": round(base_cost.architecture_structural_cost_usd + extra, 2),
    }


def build_custom_road(
    road_cfg: Dict[str, Any],
    track_width: float = 1.1,
    wheelbase: float = 1.8,
) -> Tuple[RoadProfile, float]:
    """Build a realistic 2-track RoadProfile from base ISO roughness + composable discrete proving-ground features."""
    length_m = float(np.clip(road_cfg.get("length_m", 44.0), 16.0, 120.0))
    ds = 0.01
    iso_cls = str(road_cfg.get("iso_class", "D")).upper()
    rough_scale = float(np.clip(road_cfg.get("roughness_scale", 1.0), 0.0, 3.0))
    seed = int(road_cfg.get("seed", 42))

    if iso_cls in ISO_8608_GD_N0 and rough_scale > 1e-4:
        base = generate_iso8608_profile(
            length_m=length_m,
            ds=ds,
            road_class=iso_cls,
            track_width=track_width,
            seed=seed,
            two_track_decorrelation=True,
        )
        s = base.s
        zl = base.z_left * rough_scale
        zr = base.z_right * rough_scale
    else:
        s = np.arange(-10.0, length_m + ds, ds)
        zl = np.zeros_like(s)
        zr = np.zeros_like(s)

    features = road_cfg.get("features") or []
    for feat in features:
        ftype = str(feat.get("type", "bump"))
        s0 = float(feat.get("s", 3.0))
        h = float(feat.get("height_mm", 60.0)) / 1000.0
        w = max(0.18, float(feat.get("width_m", 0.6)))
        cnt = int(np.clip(feat.get("count", 1), 1, 16))
        gap = max(w + 0.15, float(feat.get("gap_m", max(1.8, w * 2.5))))
        side = str(feat.get("side", "both"))

        def _apply_tracks(dl: np.ndarray, dr: np.ndarray, idx: int = 0) -> None:
            nonlocal zl, zr
            if side == "left":
                zl = zl + dl
            elif side == "right":
                zr = zr + dr
            elif side == "alt":
                if idx % 2 == 0:
                    zl = zl + dl
                else:
                    zr = zr + dr
            else:
                zl = zl + dl
                zr = zr + dr

        if ftype == "bump":
            for k in range(cnt):
                sk = s0 + k * gap
                u = (s - sk) / w
                mask = (u >= 0.0) & (u <= 1.0)
                # Realistic steep-shouldered trapezoidal-cosine speed bump (sharper than pure sine)
                uc = np.clip(u, 0.0, 1.0)
                prof = np.where(mask, h * np.power(np.sin(np.pi * uc), 1.35), 0.0)
                _apply_tracks(prof, prof, k)

        elif ftype == "pothole":
            depth = abs(h)
            for k in range(cnt):
                sk = s0 + k * gap
                u = (s - sk) / w
                mask = (u >= 0.0) & (u <= 1.0)
                uc = np.clip(u, 0.0, 1.0)
                # Asymmetric pothole: steeper leading drop & sharp trailing rim strike!
                bowl = np.sin(np.pi * np.power(uc, 0.78)) ** 1.25
                rim = 0.14 * np.exp(-(((uc - 0.94) / 0.045) ** 2))
                prof = np.where(mask, -depth * bowl + depth * rim, 0.0)
                _apply_tracks(prof, prof, k)

        elif ftype == "washboard":
            seg_len = max(1.5, float(feat.get("length_m", 8.0)))
            phase = math.radians(float(feat.get("phase_deg", 60.0)))
            u = (s - s0) / seg_len
            mask = (u >= 0.0) & (u <= 1.0)
            # Smooth fade-in/fade-out envelope
            env_in = np.clip((s - s0) / 0.8, 0.0, 1.0)
            env_out = np.clip((s0 + seg_len - s) / 0.8, 0.0, 1.0)
            env = np.where(mask, env_in * env_out, 0.0)
            arg = 2.0 * np.pi * np.maximum(0.0, s - s0) / w
            dl = env * h * np.sin(arg)
            dr = env * h * np.sin(arg + phase)
            if side == "left":
                zl = zl + dl
            elif side == "right":
                zr = zr + dr
            else:
                zl = zl + dl
                zr = zr + dr

        elif ftype == "twist":
            # Diagonal cross-axle moguls + dips (180 deg phase offset left vs right)
            seg_len = cnt * w
            mask = (s >= s0) & (s <= s0 + seg_len)
            env_in = np.clip((s - s0) / (0.35 * w), 0.0, 1.0)
            env_out = np.clip((s0 + seg_len - s) / (0.35 * w), 0.0, 1.0)
            env = np.where(mask, env_in * env_out, 0.0)
            arg = 2.0 * np.pi * (s - s0) / w
            zl = zl + env * (0.75 * h) * np.sin(arg)
            zr = zr - env * (0.75 * h) * np.sin(arg)

        elif ftype == "kerb":
            ramp = max(0.05, float(feat.get("ramp_m", 0.12)))
            u_up = np.clip((s - s0) / ramp, 0.0, 1.0)
            u_dn = np.clip((s - (s0 + w)) / ramp, 0.0, 1.0)
            s_up = u_up * u_up * (3.0 - 2.0 * u_up)
            s_dn = u_dn * u_dn * (3.0 - 2.0 * u_dn)
            prof = h * (s_up - s_dn)
            _apply_tracks(prof, prof, 0)

        elif ftype == "jump":
            for k in range(cnt):
                sk = s0 + k * gap
                u = (s - sk) / w
                mask = (u >= 0.0) & (u <= 1.0)
                uc = np.clip(u, 0.0, 1.0)
                # Smooth ramp up, steeper landing slope
                prof = np.where(mask, h * (0.5 * (1.0 - np.cos(2.0 * np.pi * (uc ** 0.85)))), 0.0)
                _apply_tracks(prof, prof, k)

    name = str(road_cfg.get("name", "custom_road"))
    profile = RoadProfile(name=name, s=s, z_left=zl, z_right=zr)
    return profile, length_m


def _pack_sim_params(cfg: VehicleConfig, spec: ExtendedChassisSpec, dist: Dict[str, Any]) -> _SimParamsC:
    p = _SimParamsC()
    L = cfg.wheelbase
    a_s, b_s = dist["a"], dist["b"]
    T_f, T_r = cfg.track_front, cfg.track_rear
    ts_f = cfg.front_suspension.spring_track if cfg.front_suspension.topology == "solid_axle" else T_f
    ts_r = cfg.rear_suspension.spring_track if cfg.rear_suspension.topology == "solid_axle" else T_r

    rf_p, rf_m = 0.5 * (1.0 + ts_f / T_f), 0.5 * (1.0 - ts_f / T_f)
    rr_p, rr_m = 0.5 * (1.0 + ts_r / T_r), 0.5 * (1.0 - ts_r / T_r)
    B = np.array(
        [
            [-1.0, +a_s, -0.5 * ts_f, rf_p, rf_m, 0.0, 0.0],
            [-1.0, +a_s, +0.5 * ts_f, rf_m, rf_p, 0.0, 0.0],
            [-1.0, -b_s, -0.5 * ts_r, 0.0, 0.0, rr_p, rr_m],
            [-1.0, -b_s, +0.5 * ts_r, 0.0, 0.0, rr_m, rr_p],
        ],
        dtype=float,
    )
    bar_f = [0.0, 0.0, 1.0, -1.0 / T_f, +1.0 / T_f, 0.0, 0.0]
    bar_r = [0.0, 0.0, 1.0, 0.0, 0.0, -1.0 / T_r, +1.0 / T_r]

    for i in range(4):
        for k in range(7):
            p.B[i][k] = float(B[i, k])
        p.fz_static[i] = float(dist["fz_static_corners"][i])
        p.f_sprung_st[i] = float(dist["f_sprung_corners"][i])
        p.sag_st[i] = float(dist["sag_corners_m"][i])
        p.corner_x[i] = float(a_s if i < 2 else -b_s)
        p.corner_y[i] = float((-0.5 if i % 2 == 0 else 0.5) * (T_f if i < 2 else T_r))

    for k in range(7):
        p.bar[0][k] = bar_f[k]
        p.bar[1][k] = bar_r[k]

    p.arb_k[0] = float(cfg.front_suspension.anti_roll_bar_k)
    p.arb_k[1] = float(cfg.rear_suspension.anti_roll_bar_k)

    masses = [
        dist["m_sprung"],
        dist["I_yy"],
        dist["I_xx"],
        dist["m_uf_corner"],
        dist["m_uf_corner"],
        dist["m_ur_corner"],
        dist["m_ur_corner"],
    ]
    for k in range(7):
        p.mass[k] = float(masses[k])

    for idx, (ax_cfg, tire_cfg, arch, lat_deg, lon_deg, L_d0, air_vol) in enumerate(
        [
            (
                cfg.front_suspension,
                cfg.front_tire,
                spec.arch_front,
                spec.angle_lat_front_deg,
                spec.angle_long_front_deg,
                spec.strut_length_front_m,
                spec.air_volume_front_l,
            ),
            (
                cfg.rear_suspension,
                cfg.rear_tire,
                spec.arch_rear,
                spec.angle_lat_rear_deg,
                spec.angle_long_rear_deg,
                spec.strut_length_rear_m,
                spec.air_volume_rear_l,
            ),
        ]
    ):
        a = _AxleExtC()
        a.arch = ARCH_CODES[arch]
        a.mr_arm = float(ax_cfg.motion_ratio)
        a.mr_prog = float(ax_cfg.mr_progressive)
        a.L_d0 = float(L_d0)
        rlat = math.radians(lat_deg)
        rlon = math.radians(lon_deg)
        a.d0x = float(-math.sin(rlon) * math.cos(rlat) * L_d0)
        a.d0y = float(-math.sin(rlat) * L_d0)
        a.d0z = float(math.cos(rlat) * math.cos(rlon) * L_d0)
        a.cos_eff0 = float(max(0.2, math.cos(rlat) * math.cos(rlon)))

        mr0 = max(0.15, a.mr_arm * a.cos_eff0)
        sp, dp = ax_cfg.spring, ax_cfg.damper
        a.k_lin = float(sp.k_linear)
        a.k_cub = float(sp.k_progressive)
        a.k_help = float(sp.k_helper)
        a.h_gap = float(sp.helper_gap)
        a.j_lim_s = float(sp.jounce_travel * mr0)
        a.r_lim_s = float(sp.rebound_travel * mr0)
        a.bs_k = float(sp.bump_stop_k)
        a.bs_exp = float(sp.bump_stop_exp)
        a.fric_f = float(sp.leaf_friction_force)
        a.fric_v = float(max(sp.friction_vel_scale, 1e-5))

        a.smooth = float(max(dp.smooth_transition, 1e-5))
        a.c_comp = float(dp.c_comp_ls)
        a.vk_c = float(dp.v_knee_comp)
        a.hr_c = float(dp.hs_ratio_comp)
        a.c_reb = float(dp.c_reb_ls)
        a.vk_r = float(dp.v_knee_reb)
        a.hr_r = float(dp.hs_ratio_reb)
        a.kt = float(tire_cfg.k_vertical)
        a.ct = float(tire_cfg.c_vertical)

        a.air_V0 = float(max(0.4e-3, air_vol * 1e-3))
        a.air_A0 = float(max(15e-4, spec.air_piston_area_cm2 * 1e-4))
        a.air_flare = float(spec.air_area_flare)
        a.air_gamma = float(spec.air_gamma)

        if arch == "semi_active_mr":
            a.sky_g = float(spec.mr_skyhook_gain)
            a.att_stiff = 0.0
            a.att_damp = float(spec.mr_roll_pitch_gain)
            a.gnd_g = float(spec.mr_groundhook_gain)
            a.max_f = float(spec.mr_max_yield_force_n)
            a.min_ratio = float(spec.mr_min_damping_ratio)
            a.tau = 0.008
        else:
            a.sky_g = float(spec.em_skyhook_gain)
            a.att_stiff = float(spec.em_attitude_stiff)
            a.att_damp = float(spec.em_attitude_damp)
            a.gnd_g = 480.0
            a.max_f = float(spec.em_max_force_n)
            a.min_ratio = 0.22
            a.tau = 0.005
        a.km = float(spec.em_motor_km_n_per_a)
        a.r_ohm = float(spec.em_coil_ohm)
        p.ax[idx] = a

    return p


def simulate_batch_extended(
    items: List[Tuple[VehicleConfig, ExtendedChassisSpec, Dict[str, Any]]],
    road: RoadProfile,
    speed_mps: float,
    duration_s: float,
    dt: float = 0.0025,
    enveloping: bool = True,
) -> List[Dict[str, np.ndarray]]:
    """Run compiled C++17 RK4 batch simulation across N chassis designs on a 2-track road."""
    if not items:
        return []
    n_steps = max(20, int(round(duration_s / dt)) + 1)
    t = np.linspace(0.0, duration_s, n_steps)
    half = np.empty(2 * n_steps - 1, dtype=np.float64)
    half[::2] = t
    half[1::2] = t[:-1] + 0.5 * np.diff(t)

    batch = len(items)
    c_params = (_SimParamsC * batch)()
    road_half = np.zeros((len(half), batch, 8), dtype=np.float64)

    # Cache enveloped roads by rounded contact patch chord length so batch evaluation is near-instantaneous
    env_cache: Dict[int, RoadProfile] = {}

    for i, (cfg, spec, dist) in enumerate(items):
        c_params[i] = _pack_sim_params(cfg, spec, dist)
        if enveloping:
            dt_f = dist["fz_static_corners"][0] / cfg.front_tire.k_vertical
            lc = 1.6 * math.sqrt(max(0.0, 2.0 * cfg.front_tire.unloaded_radius * dt_f))
            key_mm = int(round(lc * 200))  # 5 mm buckets
            if key_mm not in env_cache:
                env_cache[key_mm] = road.enveloped(lc)
            r_eff = env_cache[key_mm]
        else:
            r_eff = road

        zl_f, zr_f, vzl_f, vzr_f = r_eff.eval_temporal(half, speed_mps, 0.0)
        zl_r, zr_r, vzl_r, vzr_r = r_eff.eval_temporal(half, speed_mps, -cfg.wheelbase)
        road_half[:, i, 0] = zl_f
        road_half[:, i, 1] = zr_f
        road_half[:, i, 2] = zl_r
        road_half[:, i, 3] = zr_r
        road_half[:, i, 4] = vzl_f
        road_half[:, i, 5] = vzr_f
        road_half[:, i, 6] = vzl_r
        road_half[:, i, 7] = vzr_r

    out_states = np.zeros((n_steps, batch, 14), dtype=np.float64)
    out_acc = np.zeros((n_steps, batch, 3), dtype=np.float64)
    out_forces = np.zeros((n_steps, batch, 16), dtype=np.float64)

    fn = _compiled_studio_kernel()
    if fn is not None:
        fn(c_params, road_half, t, out_states, out_acc, out_forces, n_steps, batch)
    else:
        _solve_studio_batch_numpy(c_params, road_half, t, out_states, out_acc, out_forces, n_steps, batch)

    results: List[Dict[str, np.ndarray]] = []
    for i, (cfg, spec, dist) in enumerate(items):
        st = out_states[:, i, :]
        acc = out_acc[:, i, :]
        fc = out_forces[:, i, :]
        # Build B_susp to extract corner dynamic & total jounces and jounce velocities
        T_f, T_r = cfg.track_front, cfg.track_rear
        ts_f = cfg.front_suspension.spring_track if cfg.front_suspension.topology == "solid_axle" else T_f
        ts_r = cfg.rear_suspension.spring_track if cfg.rear_suspension.topology == "solid_axle" else T_r
        rf_p, rf_m = 0.5 * (1.0 + ts_f / T_f), 0.5 * (1.0 - ts_f / T_f)
        rr_p, rr_m = 0.5 * (1.0 + ts_r / T_r), 0.5 * (1.0 - ts_r / T_r)
        B = np.array(
            [
                [-1.0, +dist["a"], -0.5 * ts_f, rf_p, rf_m, 0.0, 0.0],
                [-1.0, +dist["a"], +0.5 * ts_f, rf_m, rf_p, 0.0, 0.0],
                [-1.0, -dist["b"], -0.5 * ts_r, 0.0, 0.0, rr_p, rr_m],
                [-1.0, -dist["b"], +0.5 * ts_r, 0.0, 0.0, rr_m, rr_p],
            ],
            dtype=float,
        )
        j_dyn = st[:, :7] @ B.T
        j_tot = j_dyn + dist["sag_corners_m"][None, :]
        jv = st[:, 7:14] @ B.T
        results.append(
            {
                "t": t,
                "states": st,
                "a_s": acc[:, 0],
                "pitch_acc": acc[:, 1],
                "roll_acc": acc[:, 2],
                "j_dyn": j_dyn,
                "j_tot": j_tot,
                "jv": jv,
                "f_wheel": fc[:, 0:4],
                "fz": fc[:, 4:8],
                "aux": fc[:, 8:12],
                "mr": fc[:, 12:16],
            }
        )
    return results


def compute_psd_spectrum(t: np.ndarray, sig: np.ndarray, max_hz: float = 28.0, bins: int = 84) -> List[List[float]]:
    """Compute smoothed Welch-style power spectral density [unit^2/Hz] for post-simulation visualization."""
    if len(t) < 32:
        return [[0.5, 0.0]]
    dt = float(t[1] - t[0])
    x = np.asarray(sig, dtype=float) - float(np.mean(sig))
    n = len(x)
    win = np.hanning(n)
    xf = np.fft.rfft(x * win)
    freqs = np.fft.rfftfreq(n, d=dt)
    scale = 2.0 / (max(1e-12, float(np.sum(win ** 2))) / dt)
    psd = (np.abs(xf) ** 2) * scale

    mask = (freqs >= 0.35) & (freqs <= max_hz)
    f_sub = freqs[mask]
    p_sub = psd[mask]
    if len(f_sub) == 0:
        return [[0.5, 0.0]]

    grid = np.linspace(0.4, max_hz, bins)
    # Gaussian log-smooth on frequency grid so resonant peaks (1-2 Hz sprung, 10-14 Hz wheel hop) are crystal clear
    out: List[List[float]] = []
    for fg in grid:
        bw = 0.28 + 0.035 * fg
        w = np.exp(-0.5 * (((f_sub - fg) / bw) ** 2))
        ws = float(np.sum(w))
        val = float(np.sum(w * p_sub) / ws) if ws > 1e-12 else 0.0
        out.append([round(float(fg), 2), round(val, 6)])
    return out


def compute_kinematic_curves(cfg: VehicleConfig, spec: ExtendedChassisSpec, dist: Dict[str, Any]) -> Dict[str, Any]:
    """Compute MR(j) and static Force-Deflection F_wheel(j) curves for front & rear axles across stroke."""
    curves: Dict[str, Any] = {}
    p_c = _pack_sim_params(cfg, spec, dist)
    for idx, key in enumerate(("front", "rear")):
        ax_cfg = cfg.front_suspension if idx == 0 else cfg.rear_suspension
        a = p_c.ax[idx]
        j_max = ax_cfg.spring.jounce_travel * 1.18
        j_min = -ax_cfg.spring.rebound_travel * 0.95
        js = np.linspace(j_min, j_max, 45)
        pts_mr: List[List[float]] = []
        pts_f: List[List[float]] = []
        f_sp_st = float(dist["f_sprung_corners"][2 * idx])
        for j in js:
            uz = a.d0z - a.mr_arm * j
            length = max(0.06, math.sqrt(a.d0x ** 2 + a.d0y ** 2 + uz ** 2))
            ds = (a.L_d0 - length) + 0.5 * a.mr_arm * a.cos_eff0 * a.mr_prog * (j ** 2)
            mr = max(0.12, a.mr_arm * (uz / length) + a.mr_arm * a.cos_eff0 * a.mr_prog * j)
            if a.arch == 1:
                mr0 = max(0.15, a.mr_arm * a.cos_eff0)
                pg0 = min(11.0e5, max(50.0, f_sp_st / mr0) / max(a.air_A0, 1e-4))
                p0 = 101325.0 + pg0
                eta = float(np.clip((a.air_A0 * ds) / max(a.air_V0, 2e-4), -0.58, 0.72))
                p_abs = p0 * ((1.0 / (1.0 - eta)) ** a.air_gamma)
                area = a.air_A0 * float(np.clip(1.0 + a.air_flare * ds, 0.65, 1.55))
                f_ax = (p_abs - 101325.0) * area - pg0 * a.air_A0
            else:
                f_ax = a.k_lin * ds + a.k_cub * (ds ** 3) + (a.k_help * max(0.0, ds - a.h_gap) if a.k_help > 0 else 0.0)
            if ds > a.j_lim_s:
                f_ax += a.bs_k * ((ds - a.j_lim_s) ** a.bs_exp)
            if -ds > a.r_lim_s:
                f_ax -= a.bs_k * ((-ds - a.r_lim_s) ** a.bs_exp)
            pts_mr.append([round(float(j * 1000.0), 2), round(float(mr), 4)])
            pts_f.append([round(float(j * 1000.0), 2), round(float(mr * f_ax), 1)])
        curves[key] = {"mr": pts_mr, "force": pts_f}
    return curves


def evaluate_constraints_and_summary(
    cfg: VehicleConfig,
    spec: ExtendedChassisSpec,
    dist: Dict[str, Any],
    sim_out: Dict[str, np.ndarray],
    speed_mps: float,
    road: Optional[RoadProfile] = None,
) -> Dict[str, Any]:
    """Evaluate 9 engineering safety constraints C1..C9 and full ride/handling/impact/energy telemetry."""
    pid = cfg.platform_id if cfg.platform_id in SCENARIO_PROFILES else "golf_cart"
    prof = SCENARIO_PROFILES[pid]
    lim = prof.constraints

    t = sim_out["t"]
    dt = float(t[1] - t[0])
    st = sim_out["states"]
    pitch_deg = np.degrees(st[:, 1]) + dist["static_pitch_deg"]
    roll_deg = np.degrees(st[:, 2]) + dist["static_roll_deg"]

    # Worst-seat acceleration (accounts for shifted CG to worst passenger / driver seat!)
    sx = prof.worst_seat_x_from_cg_m
    sy = prof.worst_seat_y_from_cg_m
    a_seat = sim_out["a_s"] - sx * sim_out["pitch_acc"] + sy * sim_out["roll_acc"]
    a_seat_wk = apply_iso2631_filter(a_seat, dt=dt, kind="Wk")
    warmup_mask = t >= min(0.5, 0.15 * t[-1])
    wk_rms = float(np.sqrt(np.mean(a_seat_wk[warmup_mask] ** 2)))
    vdv = float(np.sum((a_seat_wk[warmup_mask] ** 4) * dt) ** 0.25)
    peak_idx = int(np.argmax(np.abs(a_seat)))
    peak_acc = float(np.abs(a_seat[peak_idx]))

    j_tot_mm = sim_out["j_tot"] * 1000.0
    fz = sim_out["fz"]
    f_wheel = sim_out["f_wheel"]
    jv = sim_out["jv"]
    aux = sim_out["aux"]

    j_lims_m = np.array(
        [
            cfg.front_suspension.spring.jounce_travel,
            cfg.front_suspension.spring.jounce_travel,
            cfg.rear_suspension.spring.jounce_travel,
            cfg.rear_suspension.spring.jounce_travel,
        ],
        dtype=float,
    )
    j_lims_mm = j_lims_m * 1000.0
    max_j_mm = np.max(j_tot_mm, axis=0)
    min_j_mm = np.min(j_tot_mm, axis=0)
    min_margin_mm = float(np.min(j_lims_mm - max_j_mm))
    pen_mm = float(np.max(np.maximum(0.0, max_j_mm - j_lims_mm)))

    min_fz = np.min(fz, axis=0)
    sigma_fz = np.std(fz[warmup_mask], axis=0)
    dlcs = sigma_fz / np.maximum(dist["fz_static_corners"], 1.0)
    dlc_max = float(np.max(dlcs))

    # Contiguous wheel liftoff events per corner
    lift_events: List[List[List[float]]] = []
    max_lift_ms = 0.0
    lift_frac = 0.0
    for c in range(4):
        air = (fz[:, c] <= 1e-6).astype(int)
        lift_frac = max(lift_frac, float(np.mean(air[warmup_mask])))
        chg = np.diff(np.r_[0, air, 0])
        starts, ends = np.where(chg == 1)[0], np.where(chg == -1)[0]
        evs: List[List[float]] = []
        for a, b in zip(starts, ends):
            dur_ms = float((b - a) * dt * 1000.0)
            max_lift_ms = max(max_lift_ms, dur_ms)
            evs.append([round(float(t[a]), 4), round(dur_ms, 2)])
        lift_events.append(evs)

    # Handling, rollover LTR (including lateral CG offset!), and braking lock margins
    h_rc_f = cfg.front_suspension.roll_center_height
    h_rc_r = cfg.rear_suspension.roll_center_height
    h_rc = (h_rc_f * dist["b"] + h_rc_r * dist["a"]) / cfg.wheelbase
    h_arm = max(0.03, dist["h_sprung"] - h_rc)
    ts_f = cfg.front_suspension.spring_track if cfg.front_suspension.topology == "solid_axle" else cfg.track_front
    ts_r = cfg.rear_suspension.spring_track if cfg.rear_suspension.topology == "solid_axle" else cfg.track_rear
    k_phi = (
        0.5 * dist["kw_front"] * (ts_f ** 2)
        + 0.5 * dist["kw_rear"] * (ts_r ** 2)
        + cfg.front_suspension.anti_roll_bar_k
        + cfg.rear_suspension.anti_roll_bar_k
    )
    if spec.arch_front == "active_em":
        k_phi += 0.35 * spec.em_attitude_stiff * (ts_f ** 2)
    if spec.arch_rear == "active_em":
        k_phi += 0.35 * spec.em_attitude_stiff * (ts_r ** 2)

    denom_roll = max(200.0, k_phi - dist["m_sprung"] * GRAVITY * h_arm)
    roll_grad_deg_g = math.degrees((dist["m_sprung"] * GRAVITY * h_arm) / denom_roll)

    # Quasi-static & transient J-turn LTR accounting for static lateral CG offset |y_total|
    v_jt = min(8.0, max(2.0, prof.jturn_speed_fraction * cfg.max_speed_kmh / 3.6))
    steer_jt = math.radians(prof.jturn_steer_deg)
    ay_jt_g = min(0.72, (v_jt ** 2) * steer_jt / max(cfg.wheelbase * (1.0 + 0.03 * (v_jt ** 2)), 0.6) / GRAVITY)
    t_eff = 0.5 * (cfg.track_front + cfg.track_rear)
    ltr_static_ecc = (2.0 * abs(dist["y_total"])) / max(t_eff, 0.5)
    phi_jt_rad = math.radians(ay_jt_g * roll_grad_deg_g)
    ltr_jturn = min(1.35, ltr_static_ecc + (2.0 * (ay_jt_g * dist["h_cg"] + h_arm * math.sin(phi_jt_rad))) / max(t_eff, 0.5) * 1.12)
    # Also check actual dynamic LTR observed on asymmetric/twist road!
    f_left = fz[:, 0] + fz[:, 2]
    f_right = fz[:, 1] + fz[:, 3]
    ltr_road = float(np.max(np.abs(f_left - f_right) / np.maximum(100.0, f_left + f_right)))
    peak_ltr = max(ltr_jturn, 0.85 * ltr_road)

    # Braking lock margin with exact loaded CG (a_total, h_cg, m_total)
    cfg_loaded = copy.deepcopy(cfg)
    cfg_loaded.curb_mass = dist["m_total"]
    cfg_loaded.max_payload_mass = 0.0
    cfg_loaded.cg_a_curb = float(np.clip(dist["a_total"], 0.1 * cfg.wheelbase, 0.9 * cfg.wheelbase))
    cfg_loaded.cg_h_curb = dist["h_cg"]
    brk_lo = evaluate_axle_braking_balance(cfg_loaded, load_fraction=0.0, mu_surface=0.30)
    brk_hi = evaluate_axle_braking_balance(cfg_loaded, load_fraction=0.0, mu_surface=0.80)
    brk_margin = min(
        brk_lo["decel_rear_lock_g"] - brk_lo["decel_front_lock_g"],
        brk_hi["decel_rear_lock_g"] - brk_hi["decel_front_lock_g"],
    )

    # Scale dynamic road-contact thresholds physically when user builds severe multi-obstacle / deep-pothole roads
    sev = 1.0
    if road is not None:
        s_end = speed_mps * float(t[-1])
        rmask = (road.s >= -1.0) & (road.s <= s_end + 1.0)
        if np.any(rmask):
            ptp = max(
                float(np.max(road.z_left[rmask]) - np.min(road.z_left[rmask])),
                float(np.max(road.z_right[rmask]) - np.min(road.z_right[rmask])),
            )
            sev = float(np.clip(ptp / max(0.05, 1.35 * prof.obstacle_height_m), 1.0, 2.8))

    # 9 Normalized Hard Constraints g_1..g_9 (<= 0 means PASS)
    g1 = max(
        (lim.min_jounce_clearance_margin_mm - min_margin_mm) / 20.0,
        (pen_mm - lim.max_bumpstop_penetration_mm) / 10.0,
    )
    allow_lift_frac = max(0.025, lim.max_liftoff_fraction_random * (1.0 + 2.2 * (sev - 1.0)))
    allow_lift_ms = max(75.0, lim.max_contiguous_liftoff_ms * (1.0 + 0.95 * (sev - 1.0)))
    g2 = max(
        (lift_frac - allow_lift_frac) / allow_lift_frac,
        (max_lift_ms - allow_lift_ms) / allow_lift_ms,
    )
    g3 = (lim.min_ssf_laden - dist["ssf_eff"]) / lim.min_ssf_laden
    g4 = (peak_ltr - lim.max_dynamic_ltr) / lim.max_dynamic_ltr
    g5 = (lim.min_brake_lock_margin_g - brk_margin) / 0.25
    g6 = (lim.min_laden_ground_clearance_mm - dist["laden_clearance_mm"]) / lim.min_laden_ground_clearance_mm
    g7 = max(
        lim.min_motion_ratio - min(dist["mr0_front"], dist["mr0_rear"]),
        max(dist["mr0_front"], dist["mr0_rear"]) - lim.max_motion_ratio,
    ) / 0.25
    allow_dlc = max(0.40, lim.max_dynamic_load_coeff * (1.0 + 0.55 * (sev - 1.0)))
    g8 = (dlc_max - allow_dlc) / allow_dlc
    f_lo, f_hi = lim.ride_freq_band_hz
    fn_min = min(dist["fn_front_hz"], dist["fn_rear_hz"])
    fn_max = max(dist["fn_front_hz"], dist["fn_rear_hz"])
    g9 = max((f_lo - fn_min) / f_lo, (fn_max - f_hi) / f_hi)

    constraints = [float(g) for g in (g1, g2, g3, g4, g5, g6, g7, g8, g9)]
    cost_info = estimate_extended_cost_usd(cfg, spec)

    # Mechanical damping / active electrical power metrics
    damping_power_w = float(np.mean(np.sum(np.abs(f_wheel[warmup_mask] * jv[warmup_mask]), axis=1)))
    em_net_power_w = 0.0
    em_regen_power_w = 0.0
    if spec.arch_front == "active_em" or spec.arch_rear == "active_em":
        cols = [c for c in range(4) if (spec.arch_front if c < 2 else spec.arch_rear) == "active_em"]
        p_act = aux[warmup_mask][:, cols]
        em_net_power_w = float(np.mean(np.sum(p_act, axis=1)))
        em_regen_power_w = float(np.mean(np.sum(np.minimum(0.0, p_act), axis=1)))

    return {
        "wk_rms": wk_rms,
        "vdv": vdv,
        "peak_acc": peak_acc,
        "peak_time": float(t[peak_idx]),
        "max_pitch_deg": float(np.max(np.abs(pitch_deg))),
        "rms_pitch_deg": float(np.sqrt(np.mean(pitch_deg[warmup_mask] ** 2))),
        "max_roll_deg": float(np.max(np.abs(roll_deg))),
        "rms_roll_deg": float(np.sqrt(np.mean(roll_deg[warmup_mask] ** 2))),
        "roll_grad_deg_g": float(roll_grad_deg_g),
        "max_jounce_mm": max_j_mm.tolist(),
        "min_jounce_mm": min_j_mm.tolist(),
        "min_jounce_margin_mm": min_margin_mm,
        "bumpstop_pen_mm": pen_mm,
        "min_fz_n": min_fz.tolist(),
        "dlc_max": dlc_max,
        "max_liftoff_ms": max_lift_ms,
        "lift_events": lift_events,
        "peak_ltr": float(peak_ltr),
        "ssf_eff": dist["ssf_eff"],
        "brake_margin_g": float(brk_margin),
        "laden_clearance_mm": dist["laden_clearance_mm"],
        "fn_front_hz": dist["fn_front_hz"],
        "fn_rear_hz": dist["fn_rear_hz"],
        "damping_power_w": damping_power_w,
        "em_net_power_w": em_net_power_w,
        "em_regen_power_w": em_regen_power_w,
        "cost": cost_info,
        "constraints": constraints,
        "passed_constraints": int(sum(g <= 1e-9 for g in constraints)),
        "all_pass": bool(all(g <= 1e-9 for g in constraints)),
        "a_seat": a_seat,
        "a_seat_wk": a_seat_wk,
        "pitch_deg_series": pitch_deg,
        "roll_deg_series": roll_deg,
    }


def build_trace_payload(
    cfg: VehicleConfig,
    spec: ExtendedChassisSpec,
    dist: Dict[str, Any],
    road: RoadProfile,
    speed_mps: float,
    sim_out: Dict[str, np.ndarray],
    metrics: Dict[str, Any],
) -> Dict[str, Any]:
    """Package compact, high-resolution time-domain frames, road mesh, PSD, and hysteresis loops for UI."""
    t = sim_out["t"]
    st = sim_out["states"]
    a_seat = metrics["a_seat"]
    j_mm = sim_out["j_tot"] * 1000.0
    jv = sim_out["jv"]
    fz = sim_out["fz"]
    fw = sim_out["f_wheel"]
    aux = sim_out["aux"]

    # Include static attitude offset so 3D vehicle displays real asymmetric static lean/sag + dynamic motion!
    z_heave = st[:, 0] - dist["static_heave_mm"] / 1000.0
    theta_tot = st[:, 1] + math.radians(dist["static_pitch_deg"])
    phi_tot = st[:, 2] + math.radians(dist["static_roll_deg"])

    peak_idx = int(np.argmax(np.abs(a_seat)))
    stride = max(1, len(t) // 360)
    crit = np.r_[
        np.arange(0, len(t), stride),
        len(t) - 1,
        peak_idx,
        j_mm.argmax(axis=0),
        j_mm.argmin(axis=0),
        fz.argmin(axis=0),
    ]
    sample = np.unique(np.clip(crit, 0, len(t) - 1))

    # Frame columns (26 cols):
    # 0:t, 1:z_s, 2:pitch_rad, 3:roll_rad, 4..7:zu_FL..RR,
    # 8:seat_acc, 9..12:j_FL..RR_mm, 13..16:Fz_FL..RR_N,
    # 17..20:Fwheel_FL..RR_N, 21..24:aux_FL..RR (P_bar / I_A / P_W / Fd_N), 25:seat_wk_acc
    frame_mat = np.column_stack(
        [
            t[sample],
            z_heave[sample],
            theta_tot[sample],
            phi_tot[sample],
            st[sample, 3:7],
            a_seat[sample],
            j_mm[sample],
            fz[sample],
            fw[sample],
            aux[sample],
            metrics["a_seat_wk"][sample],
        ]
    )

    road_ds = 0.04
    road_s = np.arange(-cfg.wheelbase - 4.0, speed_mps * t[-1] + 6.0, road_ds)
    zl, zr, *_ = road.eval_spatial(road_s)

    # Operating hysteresis loop (F_wheel vs jounce_mm) & Damper/Actuator velocity dyna loop (F_wheel vs jv_mps)
    loop_stride = max(1, len(t) // 220)
    hyst_front = np.round(np.column_stack([j_mm[::loop_stride, 0], fw[::loop_stride, 0]]), 2).tolist()
    hyst_rear = np.round(np.column_stack([j_mm[::loop_stride, 2], fw[::loop_stride, 2]]), 2).tolist()
    dyno_front = np.round(np.column_stack([jv[::loop_stride, 0], fw[::loop_stride, 0]]), 3).tolist()
    dyno_rear = np.round(np.column_stack([jv[::loop_stride, 2], fw[::loop_stride, 2]]), 3).tolist()

    psd = compute_psd_spectrum(t, a_seat, max_hz=26.0, bins=78)
    kin = compute_kinematic_curves(cfg, spec, dist)

    summary_clean = {
        k: v
        for k, v in metrics.items()
        if k not in ("a_seat", "a_seat_wk", "pitch_deg_series", "roll_deg_series")
    }

    return {
        "v": float(speed_mps),
        "duration": float(t[-1]),
        "step": float(t[1] - t[0]),
        "s0": float(road_s[0]),
        "ds": road_ds,
        "road": np.round(np.column_stack([zl, zr]) * 1000.0, 2).tolist(),
        "frames": np.round(frame_mat, 5).tolist(),
        "psd": psd,
        "hysteresis": {"front": hyst_front, "rear": hyst_rear},
        "dyno": {"front": dyno_front, "rear": dyno_rear},
        "kinematics": kin,
        "metrics": summary_clean,
        "load_dist": {
            k: (v.tolist() if isinstance(v, np.ndarray) else v)
            for k, v in dist.items()
        },
    }
