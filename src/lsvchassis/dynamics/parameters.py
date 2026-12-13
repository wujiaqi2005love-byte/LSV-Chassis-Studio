"""Parameterized vehicle, suspension, tire, and terrain configurations.

Supports loading/saving YAML platform configurations and computing load-case-specific
mass, center-of-gravity, and inertia properties from curb + payload distributions.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import math
import yaml

from lsvchassis.dynamics.base import GRAVITY


@dataclass
class SpringParams:
    """Nonlinear spring + bump-stop + leaf-friction parameters (at component axis)."""

    k_linear: float = 22000.0          # primary spring rate [N/m]
    k_progressive: float = 0.0         # cubic progressive coefficient [N/m^3]
    k_helper: float = 0.0              # secondary stage additional stiffness [N/m]
    helper_gap: float = 0.04           # compression deflection where helper engages [m]
    preload_deflection: float = 0.0    # assembly preload deflection beyond static [m]
    jounce_travel: float = 0.070       # clear jounce travel before bump stop [m]
    rebound_travel: float = 0.050      # clear rebound travel before rebound stop [m]
    bump_stop_k: float = 2.5e6         # bump stop stiffness coefficient [N/m^p]
    bump_stop_exp: float = 2.0         # bump stop power-law exponent [-]
    leaf_friction_force: float = 0.0   # dry / inter-leaf friction force amplitude [N]
    friction_vel_scale: float = 0.01   # smooth tanh regularization velocity [m/s]


@dataclass
class DamperParams:
    """Asymmetric digressive / piecewise-linear damper parameters (at damper shaft)."""

    c_comp_ls: float = 1200.0          # low-speed compression damping [N*s/m]
    c_reb_ls: float = 2400.0           # low-speed rebound damping [N*s/m]
    v_knee_comp: float = 0.15          # compression blow-off knee speed [m/s]
    v_knee_reb: float = 0.15           # rebound blow-off knee speed [m/s]
    hs_ratio_comp: float = 0.45        # high-speed / low-speed slope ratio in compression [-]
    hs_ratio_reb: float = 0.40         # high-speed / low-speed slope ratio in rebound [-]
    smooth_transition: float = 0.015   # smooth corner width at knee [m/s]


@dataclass
class AxleSuspensionParams:
    """Per-axle suspension geometry, topology, and component parameters."""

    topology: str = "independent"      # 'independent' or 'solid_axle'
    motion_ratio: float = 0.85         # lever ratio d(spring)/d(wheel) [-]
    mr_progressive: float = 0.0        # d(MR)/d(jounce) [1/m] for rising-rate linkage
    damper_angle_deg: float = 12.0     # inclination from vertical [deg]
    spring_track: float = 0.90         # lateral distance between springs (for solid axle) [m]
    roll_center_height: float = 0.10   # kinematic roll center height above ground [m]
    anti_roll_bar_k: float = 0.0       # auxiliary roll stiffness at wheel plane [N*m/rad]
    unsprung_mass_corner: float = 22.0 # unsprung mass per wheel corner [kg]
    spring: SpringParams = field(default_factory=SpringParams)
    damper: DamperParams = field(default_factory=DamperParams)

    @property
    def effective_mr(self) -> float:
        """Zero-deflection effective motion ratio including mounting angle."""
        return self.motion_ratio * math.cos(math.radians(self.damper_angle_deg))


@dataclass
class TireParams:
    """Vertical, longitudinal, and lateral tire properties."""

    name: str = "18x8.50-8_Turf"
    unloaded_radius: float = 0.2286    # outer radius R_0 [m]
    width: float = 0.215               # section/tread width b [m]
    inflation_pressure_bar: float = 1.4
    k_carcass: float = 35000.0         # structural carcass vertical stiffness [N/m]
    k_pressure_coeff: float = 65000.0  # stiffness gain per bar of inflation [N/(m*bar)]
    c_vertical: float = 250.0          # tire vertical structural damping [N*s/m]
    carcass_ground_pressure_kpa: float = 25.0  # carcass stiffness equivalent pressure [kPa]
    wheel_inertia: float = 0.45        # rotational inertia about spin axis [kg*m^2]
    rolling_resistance_c0: float = 0.015
    # Magic Formula / Dugoff handling parameters
    nominal_load: float = 1800.0       # F_z0 [N]
    mu_peak: float = 0.85              # peak friction at F_z0 on dry pavement [-]
    load_sensitivity: float = 0.10     # fractional mu drop per F_z0 increase [-]
    cornering_stiffness_norm: float = 11.5  # C_alpha / F_z at F_z0 [1/rad]
    long_stiffness_norm: float = 15.0  # C_kappa / F_z at F_z0 [1/unit_slip]
    mf_C_lat: float = 1.30             # Magic Formula lateral shape factor C_y
    mf_E_lat: float = -0.50            # Magic Formula lateral curvature factor E_y
    mf_C_long: float = 1.60            # Magic Formula longitudinal shape factor C_x
    mf_E_long: float = 0.10            # Magic Formula longitudinal curvature factor E_x
    relaxation_length: float = 0.20    # lateral relaxation length sigma_alpha [m]

    @property
    def k_vertical(self) -> float:
        """Inflation-pressure-dependent vertical stiffness K_t(p) [N/m] (Rhyne-type linear-in-p law)."""
        return self.k_carcass + self.k_pressure_coeff * self.inflation_pressure_bar


@dataclass
class SoilParams:
    """Bekker-Wong & Janosi-Hanamoto deformable terrain parameters (SI units; k_c, k_phi in kPa-based convention)."""

    name: str = "dry_sand"
    is_deformable: bool = False
    n: float = 1.10                    # Bekker sinkage exponent [-]
    k_c_kpa: float = 0.99              # cohesive modulus k_c [kN/m^(n+1)]
    k_phi_kpa: float = 1528.4          # frictional modulus k_phi [kN/m^(n+2)]
    cohesion_kpa: float = 1.04         # soil cohesion c [kPa]
    friction_angle_deg: float = 28.0   # internal shearing angle phi_s [deg]
    shear_deformation_m: float = 0.025 # Janosi-Hanamoto shear modulus K_s [m]


@dataclass
class LoadCase:
    """Payload configuration added onto the curb vehicle."""

    name: str = "curb"
    payload_mass: float = 0.0          # added payload mass [kg]
    payload_cg_x: float = -0.15        # longitudinal position relative to midpoint/curb CG [m] (x from front axle set below)
    payload_cg_x_from_front: Optional[float] = None  # distance behind front axle [m]
    payload_cg_z: float = 0.85         # height of payload CG above ground [m]


@dataclass
class VehicleConfig:
    """Unified multi-platform chassis specification."""

    platform_id: str = "golf_cart"
    display_name: str = "Golf Cart (2-Seat Baseline, ASSUMED)"
    is_assumed_placeholder: bool = True
    curb_mass: float = 500.0           # total curb mass (sprung + unsprung) [kg]
    wheelbase: float = 1.65            # L [m]
    track_front: float = 0.88          # T_f [m]
    track_rear: float = 0.98           # T_r [m]
    cg_a_curb: float = 0.92            # distance from front axle to total curb CG [m]
    cg_h_curb: float = 0.55            # total curb CG height above ground [m]
    iyy_curb: float = 340.0            # sprung pitch moment of inertia [kg*m^2]
    ixx_curb: float = 115.0            # sprung roll moment of inertia [kg*m^2]
    izz_curb: float = 380.0            # total yaw moment of inertia [kg*m^2]
    ground_clearance_curb: float = 0.145
    max_speed_kmh: float = 24.0
    brake_bias_front: float = 0.62     # fraction of brake torque at front axle [-]
    drive_bias_front: float = 0.0      # 0 = RWD, 1 = FWD, 0.5 = 4WD
    front_suspension: AxleSuspensionParams = field(default_factory=AxleSuspensionParams)
    rear_suspension: AxleSuspensionParams = field(default_factory=AxleSuspensionParams)
    front_tire: TireParams = field(default_factory=TireParams)
    rear_tire: TireParams = field(default_factory=TireParams)
    soil: SoilParams = field(default_factory=SoilParams)
    nominal_payload_mass: float = 160.0
    max_payload_mass: float = 200.0
    payload_x_from_front: float = 1.05
    payload_cg_z: float = 0.85

    def with_load_fraction(self, fraction: float) -> Dict[str, float]:
        """Compute total/sprung masses, CG location (a, b, h_cg, h_s), and inertias for payload fraction in [0, 1]."""
        m_p = float(fraction) * self.max_payload_mass
        m_uf = 2.0 * self.front_suspension.unsprung_mass_corner
        m_ur = 2.0 * self.rear_suspension.unsprung_mass_corner
        m_u = m_uf + m_ur
        m_s_curb = self.curb_mass - m_u
        if m_s_curb <= 0:
            raise ValueError("Sprung curb mass must be positive.")

        m_tot = self.curb_mass + m_p
        m_s = m_s_curb + m_p

        a_tot = (self.curb_mass * self.cg_a_curb + m_p * self.payload_x_from_front) / m_tot
        b_tot = self.wheelbase - a_tot
        h_tot = (self.curb_mass * self.cg_h_curb + m_p * self.payload_cg_z) / m_tot

        # Unsprung CG heights approximated by unloaded tire radii; extract sprung CG
        x_u = (m_uf * 0.0 + m_ur * self.wheelbase) / m_u
        z_u = (m_uf * self.front_tire.unloaded_radius + m_ur * self.rear_tire.unloaded_radius) / m_u
        a_s = (m_tot * a_tot - m_u * x_u) / m_s
        b_s = self.wheelbase - a_s
        h_s = (m_tot * h_tot - m_u * z_u) / m_s

        # Parallel-axis increment to inertias from payload mass
        dx_p = self.payload_x_from_front - a_s
        dz_p = self.payload_cg_z - h_s
        iyy = self.iyy_curb + m_p * (dx_p ** 2 + dz_p ** 2 + 0.12)
        ixx = self.ixx_curb + m_p * (dz_p ** 2 + (0.22 * self.track_rear) ** 2)
        izz = self.izz_curb + m_p * (dx_p ** 2 + (0.22 * self.track_rear) ** 2)

        return {
            "m_total": m_tot,
            "m_sprung": m_s,
            "m_uf": m_uf,
            "m_ur": m_ur,
            "a": a_s,
            "b": b_s,
            "a_total": a_tot,
            "b_total": b_tot,
            "h_cg": h_tot,
            "h_sprung": h_s,
            "I_yy": iyy,
            "I_xx": ixx,
            "I_zz": izz,
            "F_zf_static": m_tot * GRAVITY * (b_tot / self.wheelbase),
            "F_zr_static": m_tot * GRAVITY * (a_tot / self.wheelbase),
        }

    def to_yaml(self, path: str | Path) -> None:
        Path(path).write_text(yaml.safe_dump(asdict(self), sort_keys=False))

    @classmethod
    def from_yaml(cls, path: str | Path) -> "VehicleConfig":
        raw: Dict[str, Any] = yaml.safe_load(Path(path).read_text())

        def _coerce_floats(d: Dict[str, Any]) -> Dict[str, Any]:
            out: Dict[str, Any] = {}
            for k, val in d.items():
                if isinstance(val, str):
                    try:
                        out[k] = float(val)
                        continue
                    except ValueError:
                        pass
                out[k] = val
            return out

        def _build_axle(d: Dict[str, Any]) -> AxleSuspensionParams:
            d = dict(d)
            sp = SpringParams(**_coerce_floats(d.pop("spring", {})))
            dp = DamperParams(**_coerce_floats(d.pop("damper", {})))
            return AxleSuspensionParams(spring=sp, damper=dp, **_coerce_floats(d))

        fs = _build_axle(raw.pop("front_suspension", {}))
        rs = _build_axle(raw.pop("rear_suspension", {}))
        ft = TireParams(**_coerce_floats(raw.pop("front_tire", {})))
        rt = TireParams(**_coerce_floats(raw.pop("rear_tire", {})))
        soil = SoilParams(**_coerce_floats(raw.pop("soil", {})))
        return cls(
            front_suspension=fs,
            rear_suspension=rs,
            front_tire=ft,
            rear_tire=rt,
            soil=soil,
            **_coerce_floats(raw),
        )
