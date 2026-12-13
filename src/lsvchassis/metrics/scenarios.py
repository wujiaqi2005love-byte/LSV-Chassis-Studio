"""Scenario-specific operating profiles, performance targets, and hard safety constraints.

Every numerical threshold below is flagged `is_assumed_threshold = True` until company
test engineers and purchased standards (ANSI/OPEI Z130.1, Z135, ANSI/ROHVA 1, GB/T 21268-2014;
Data Requests DR-10 & DR-12) confirm production sign-off values.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class SafetyConstraintLimits:
    """Hard safety & packaging boundary thresholds (all evaluated in WORST CASE across load fractions)."""

    is_assumed_threshold: bool = True
    min_jounce_clearance_margin_mm: float = 5.0    # C1: s_jounce - peak_jounce >= margin (negative => bump-stop hit; allow controlled hit on extreme offroad)
    max_bumpstop_penetration_mm: float = 4.0       # C1b: max elastomeric bump-stop compression allowed on design obstacle [mm]
    max_liftoff_fraction_random: float = 0.010     # C2a: F_z == 0 for <= 1% of random road
    max_contiguous_liftoff_ms: float = 50.0        # C2b: single wheel airborne duration <= 50 ms
    min_ssf_laden: float = 0.80                    # C3: Static Stability Factor T_eff / (2 * h_cg) >= min_ssf
    max_dynamic_ltr: float = 0.90                  # C4: peak J-turn |LTR| <= 0.90
    min_brake_lock_margin_g: float = 0.0           # C5: front axle must lock at or before rear axle at mu=0.3 and mu=0.8
    min_laden_ground_clearance_mm: float = 105.0   # C6: static ground clearance at full GVW >= min [mm]
    min_motion_ratio: float = 0.45                 # C7a: packaging lower bound on effective lever ratio
    max_motion_ratio: float = 1.05                 # C7b: packaging upper bound
    max_dynamic_load_coeff: float = 0.42           # C8: dynamic tire load ratio sigma_Fz / F_z0 <= limit
    ride_freq_band_hz: Tuple[float, float] = (0.95, 2.35)  # C9: sprung ride freq [f_min, f_max] across BOTH curb and GVW


@dataclass(frozen=True)
class ScenarioProfile:
    """Operating environment, worst-seat coordinates, targets, objective weights, and constraints per platform."""

    platform_id: str
    description: str
    road_class: str                        # ISO 8608 road roughness class ('B', 'C', 'D', 'E')
    cruise_speed_fraction: float           # fraction of max_speed_kmh for continuous ride & energy evaluation
    obstacle_height_m: float               # design speed-hump / rock / rut height [m]
    obstacle_width_m: float                # obstacle length [m]
    obstacle_speed_mps: float              # obstacle traversal speed [m/s]
    obstacle_asymmetric: bool              # one-sided obstacle to test coupled heave-pitch-roll impact
    jturn_steer_deg: float                 # road-wheel steer angle for rollover/handling check [deg]
    jturn_speed_fraction: float            # fraction of max_speed_kmh for J-turn
    worst_seat_x_from_cg_m: float          # longitudinal offset from CG (+forward, -rear row!) [m]
    worst_seat_y_from_cg_m: float          # lateral offset from CG (+left outer passenger) [m]
    kus_target_band_deg_per_g: Tuple[float, float]
    load_fractions: Tuple[float, ...]      # load fractions evaluated (e.g. 0.0 curb, 0.5 nominal, 1.0 full GVW)
    # 6 canonical objective weights for scalar compromise selection (ride, attitude/impact, grip, handling, energy/mobility, cost)
    compromise_weights: Tuple[float, float, float, float, float, float]
    # Reference target values used for engineering target-satisfaction audit
    targets: Dict[str, float]
    constraints: SafetyConstraintLimits


SCENARIO_PROFILES: Dict[str, ScenarioProfile] = {
    "golf_cart": ScenarioProfile(
        platform_id="golf_cart",
        description="Resort turf & paver cart paths, 55 mm speed humps, frequent curb/laden transitions",
        road_class="C",
        cruise_speed_fraction=0.80,
        obstacle_height_m=0.055,
        obstacle_width_m=0.50,
        obstacle_speed_mps=4.5,
        obstacle_asymmetric=True,
        jturn_steer_deg=10.5,
        jturn_speed_fraction=0.85,
        worst_seat_x_from_cg_m=-0.25,
        worst_seat_y_from_cg_m=0.32,
        kus_target_band_deg_per_g=(0.4, 3.0),
        load_fractions=(0.0, 0.5, 1.0),
        compromise_weights=(0.28, 0.16, 0.14, 0.14, 0.10, 0.18),
        targets={
            "iso2631_wk_seat_rms_mps2": 0.65,   # ISO 2631-1 'little/fairly uncomfortable' boundary ~0.5-0.8
            "obstacle_peak_seat_acc_mps2": 8.5,
            "dynamic_load_coeff_max": 0.25,
            "peak_dynamic_ltr": 0.78,
            "energy_wh_per_km": 48.0,
            "total_chassis_bom_cost_usd": 820.0,
        },
        constraints=SafetyConstraintLimits(
            min_jounce_clearance_margin_mm=2.0,
            max_bumpstop_penetration_mm=3.0,
            max_liftoff_fraction_random=0.010,
            max_contiguous_liftoff_ms=65.0,
            min_ssf_laden=0.72,
            max_dynamic_ltr=0.88,
            min_brake_lock_margin_g=0.0,
            min_laden_ground_clearance_mm=105.0,
            max_dynamic_load_coeff=0.38,
            ride_freq_band_hz=(1.10, 2.25),
        ),
    ),
    "sightseeing": ScenarioProfile(
        platform_id="sightseeing",
        description="11-seat scenic shuttle on paved park roads & 60 mm speed humps; extreme payload/curb swing (0 -> +900 kg) and high-CG rollover sensitivity",
        road_class="B",
        cruise_speed_fraction=0.75,
        obstacle_height_m=0.060,
        obstacle_width_m=0.60,
        obstacle_speed_mps=4.5,
        obstacle_asymmetric=False,
        jturn_steer_deg=9.5,
        jturn_speed_fraction=0.85,
        worst_seat_x_from_cg_m=-1.25,  # rear-most bench row overhang experiences severe pitch-amplified bounce!
        worst_seat_y_from_cg_m=0.48,
        kus_target_band_deg_per_g=(0.6, 3.8),
        load_fractions=(0.0, 0.5, 1.0),
        compromise_weights=(0.26, 0.20, 0.12, 0.18, 0.10, 0.14),
        targets={
            "iso2631_wk_seat_rms_mps2": 0.55,
            "obstacle_peak_seat_acc_mps2": 7.5,
            "dynamic_load_coeff_max": 0.22,
            "peak_dynamic_ltr": 0.72,
            "energy_wh_per_km": 95.0,
            "total_chassis_bom_cost_usd": 1350.0,
        },
        constraints=SafetyConstraintLimits(
            min_jounce_clearance_margin_mm=3.0,
            max_bumpstop_penetration_mm=3.0,
            max_liftoff_fraction_random=0.005,
            max_contiguous_liftoff_ms=55.0,
            min_ssf_laden=0.73,
            max_dynamic_ltr=0.85,
            min_brake_lock_margin_g=0.0,
            min_laden_ground_clearance_mm=120.0,
            max_dynamic_load_coeff=0.35,
            ride_freq_band_hz=(1.05, 2.15),
        ),
    ),
    "beach_buggy": ScenarioProfile(
        platform_id="beach_buggy",
        description="Coastal dry/wet sand dunes, washboard sand ripples (ISO class D), soft-soil flotation & traction critical",
        road_class="D",
        cruise_speed_fraction=0.70,
        obstacle_height_m=0.095,
        obstacle_width_m=0.75,
        obstacle_speed_mps=7.0,
        obstacle_asymmetric=True,
        jturn_steer_deg=11.0,
        jturn_speed_fraction=0.75,
        worst_seat_x_from_cg_m=-0.15,
        worst_seat_y_from_cg_m=0.38,
        kus_target_band_deg_per_g=(0.3, 3.2),
        load_fractions=(0.0, 0.5, 1.0),
        compromise_weights=(0.18, 0.18, 0.16, 0.14, 0.22, 0.12),
        targets={
            "iso2631_wk_seat_rms_mps2": 1.15,
            "obstacle_peak_seat_acc_mps2": 12.0,
            "dynamic_load_coeff_max": 0.30,
            "peak_dynamic_ltr": 0.55,
            "energy_wh_per_km": 165.0,
            "total_chassis_bom_cost_usd": 1450.0,
        },
        constraints=SafetyConstraintLimits(
            min_jounce_clearance_margin_mm=5.0,
            max_bumpstop_penetration_mm=8.0,
            max_liftoff_fraction_random=0.025,
            max_contiguous_liftoff_ms=95.0,
            min_ssf_laden=1.10,
            max_dynamic_ltr=0.80,
            min_brake_lock_margin_g=0.0,
            min_laden_ground_clearance_mm=195.0,
            max_dynamic_load_coeff=0.45,
            ride_freq_band_hz=(1.05, 2.00),
        ),
    ),
    "offroad_single": ScenarioProfile(
        platform_id="offroad_single",
        description="High-speed rough off-road trail (ISO class D/E), 140 mm rock/whoop impacts, high lateral agility",
        road_class="D",
        cruise_speed_fraction=0.65,
        obstacle_height_m=0.140,
        obstacle_width_m=0.90,
        obstacle_speed_mps=9.5,
        obstacle_asymmetric=True,
        jturn_steer_deg=11.0,
        jturn_speed_fraction=0.70,
        worst_seat_x_from_cg_m=-0.05,
        worst_seat_y_from_cg_m=0.0,  # central single-seat cockpit!
        kus_target_band_deg_per_g=(0.2, 2.5),
        load_fractions=(0.0, 0.5, 1.0),
        compromise_weights=(0.18, 0.22, 0.20, 0.18, 0.12, 0.10),
        targets={
            "iso2631_wk_seat_rms_mps2": 1.35,
            "obstacle_peak_seat_acc_mps2": 14.5,
            "dynamic_load_coeff_max": 0.32,
            "peak_dynamic_ltr": 0.55,
            "energy_wh_per_km": 175.0,
            "total_chassis_bom_cost_usd": 1850.0,
        },
        constraints=SafetyConstraintLimits(
            min_jounce_clearance_margin_mm=10.0,
            max_bumpstop_penetration_mm=12.0,
            max_liftoff_fraction_random=0.050,
            max_contiguous_liftoff_ms=190.0,
            min_ssf_laden=1.20,
            max_dynamic_ltr=0.80,
            min_brake_lock_margin_g=0.0,
            min_laden_ground_clearance_mm=260.0,
            max_dynamic_load_coeff=0.52,
            ride_freq_band_hz=(1.15, 2.15),
        ),
    ),
}
