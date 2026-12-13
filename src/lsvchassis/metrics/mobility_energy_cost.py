"""Off-road traversability, rolling resistance / energy consumption, and parametric BOM cost metrics.

Covers Metrics 10, 12, and 13 from Phase 3 specification.
Note: Component cost coefficients are explicitly flagged as ASSUMED PARAMETRIC PLACEHOLDERS
until company purchasing supplies actual catalogue unit prices (Data Request DR-08).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from lsvchassis.dynamics.base import GRAVITY
from lsvchassis.dynamics.parameters import AxleSuspensionParams, SoilParams, TireParams, VehicleConfig
from lsvchassis.dynamics.suspension import corner_wheel_rate_linear
from lsvchassis.dynamics.terramechanics import SOIL_PRESETS, evaluate_soft_soil_wheel


@dataclass
class TraversabilityMetrics:
    laden_ground_clearance_mm: float     # Metric 10a: laden static ground clearance accounting for sag [mm]
    ramp_breakover_angle_deg: float      # Metric 10b: geometric ramp break-over angle [deg]
    step_climb_ratio: float              # Metric 10c: laden clearance / front unloaded tire radius [-]
    soft_soil_drawbar_to_weight: float   # Metric 10d: net 4-wheel drawbar pull / (m*g) at 25% slip [-]
    max_soft_soil_sinkage_mm: float      # Metric 10e: max front/rear wheel sinkage on reference soil [mm]
    belly_drag_clearance_margin_mm: float  # Metric 10f: laden ground clearance - max sinkage [mm]


@dataclass
class EnergyConsumptionMetrics:
    rolling_resistance_power_w: float    # Tire rolling / soil compaction resistance power [W]
    suspension_damping_power_w: float    # Mean mechanical power dissipated by 4 dampers on rough road [W]
    aerodynamic_drag_power_w: float      # Aerodynamic drag power at cruise speed [W]
    energy_wh_per_km: float              # Metric 12a: specific energy consumption [Wh/km]
    energy_wh_per_ton_km: float          # Metric 12b: payload-normalized specific energy [Wh/(t*km)]


@dataclass
class ComponentCostMetrics:
    is_assumed_parametric_cost: bool     # Always True until DR-08 purchasing data arrive
    springs_cost_usd: float
    dampers_cost_usd: float
    tires_wheels_cost_usd: float
    anti_roll_bars_cost_usd: float
    architecture_structural_cost_usd: float
    total_chassis_bom_cost_usd: float    # Metric 13: estimated variable chassis BOM cost [USD]


def evaluate_traversability(
    cfg: VehicleConfig,
    load_fraction: float = 1.0,
    soil_override: SoilParams | None = None,
) -> TraversabilityMetrics:
    """Compute geometric clearance and Bekker-Wong soft-ground mobility metrics (Metric 10)."""
    props_curb = cfg.with_load_fraction(0.0)
    props_load = cfg.with_load_fraction(load_fraction)

    kw_f, _ = corner_wheel_rate_linear(cfg.front_suspension)
    kw_r, _ = corner_wheel_rate_linear(cfg.rear_suspension)
    kr_f = (2.0 * kw_f * 2.0 * cfg.front_tire.k_vertical) / (2.0 * kw_f + 2.0 * cfg.front_tire.k_vertical)
    kr_r = (2.0 * kw_r * 2.0 * cfg.rear_tire.k_vertical) / (2.0 * kw_r + 2.0 * cfg.rear_tire.k_vertical)

    # Additional static sag from payload relative to curb ground_clearance_curb (reduced by spring preload)
    df_f = max(0.0, (props_load["F_zf_static"] - props_curb["F_zf_static"]) / max(kr_f, 1.0) - 0.35 * cfg.front_suspension.spring.preload_deflection)
    df_r = max(0.0, (props_load["F_zr_static"] - props_curb["F_zr_static"]) / max(kr_r, 1.0) - 0.35 * cfg.rear_suspension.spring.preload_deflection)
    sag = max(df_f, df_r)

    h_gc = max(0.02, cfg.ground_clearance_curb - sag)
    breakover_deg = math.degrees(2.0 * math.atan2(2.0 * h_gc, cfg.wheelbase))
    step_ratio = h_gc / max(cfg.front_tire.unloaded_radius, 0.1)

    soil = soil_override if soil_override is not None else (
        cfg.soil if cfg.soil.is_deformable else SOIL_PRESETS["sandy_loam_turf"]
    )

    #Driven wheels generate tractive thrust; non-driven wheels incur compaction/flex rolling resistance (slip = 0)
    df = cfg.drive_bias_front
    slip_f = 0.25 if df > 0.05 else 0.0
    slip_r = 0.25 if (1.0 - df) > 0.05 else 0.0

    sw_f = evaluate_soft_soil_wheel(0.5 * props_load["F_zf_static"], slip_f, 0.0, cfg.front_tire, soil)
    sw_r = evaluate_soft_soil_wheel(0.5 * props_load["F_zr_static"], slip_r, 0.0, cfg.rear_tire, soil)

    dp_f = sw_f.drawbar_pull_n if df > 0.05 else -sw_f.total_resistance_n
    dp_r = sw_r.drawbar_pull_n if (1.0 - df) > 0.05 else -sw_r.total_resistance_n
    total_dp = 2.0 * dp_f + 2.0 * dp_r
    dp_to_w = total_dp / (props_load["m_total"] * GRAVITY)

    max_sink_mm = 1000.0 * max(sw_f.sinkage_m, sw_r.sinkage_m)
    h_gc_mm = 1000.0 * h_gc
    return TraversabilityMetrics(
        laden_ground_clearance_mm=h_gc_mm,
        ramp_breakover_angle_deg=breakover_deg,
        step_climb_ratio=step_ratio,
        soft_soil_drawbar_to_weight=dp_to_w,
        max_soft_soil_sinkage_mm=max_sink_mm,
        belly_drag_clearance_margin_mm=h_gc_mm - max_sink_mm,
    )


def evaluate_energy_consumption(
    cfg: VehicleConfig,
    load_fraction: float = 0.5,
    speed_mps: float | None = None,
    mean_damping_power_w: float = 0.0,
    drivetrain_efficiency: float = 0.84,
) -> EnergyConsumptionMetrics:
    """Compute Metric 12 (specific energy consumption in Wh/km including tire, soil, aero, and damper losses)."""
    v = max(0.5, (0.75 * cfg.max_speed_kmh / 3.6) if speed_mps is None else float(speed_mps))
    props = cfg.with_load_fraction(load_fraction)

    if cfg.soil.is_deformable:
        sw_f = evaluate_soft_soil_wheel(0.5 * props["F_zf_static"], 0.05, 0.0, cfg.front_tire, cfg.soil)
        sw_r = evaluate_soft_soil_wheel(0.5 * props["F_zr_static"], 0.05, 0.0, cfg.rear_tire, cfg.soil)
        f_roll = 2.0 * sw_f.total_resistance_n + 2.0 * sw_r.total_resistance_n
    else:
        # Inflation pressure inversely affects hard-surface rolling resistance: c_rr(p) ~ c_0 * (p_ref / p)^0.35
        c_f = cfg.front_tire.rolling_resistance_c0 * ((1.5 / max(cfg.front_tire.inflation_pressure_bar, 0.25)) ** 0.35)
        c_r = cfg.rear_tire.rolling_resistance_c0 * ((1.5 / max(cfg.rear_tire.inflation_pressure_bar, 0.25)) ** 0.35)
        f_roll = props["F_zf_static"] * c_f + props["F_zr_static"] * c_r

    p_rr = f_roll * v
    rho_cda = 0.5 * 1.225 * 0.75 * 1.6
    p_aero = rho_cda * (v ** 3)
    p_damp = max(0.0, float(mean_damping_power_w))

    p_elec = (p_rr + p_aero + p_damp) / max(drivetrain_efficiency, 0.2)
    v_kmh = v * 3.6
    wh_per_km = p_elec / v_kmh
    tons = props["m_total"] / 1000.0
    return EnergyConsumptionMetrics(
        rolling_resistance_power_w=p_rr,
        suspension_damping_power_w=p_damp,
        aerodynamic_drag_power_w=p_aero,
        energy_wh_per_km=wh_per_km,
        energy_wh_per_ton_km=wh_per_km / max(tons, 0.1),
    )


def evaluate_component_cost(cfg: VehicleConfig) -> ComponentCostMetrics:
    """Parametric chassis BOM cost estimator [USD] (ASSUMED PLACEHOLDER awaiting purchasing DR-08).

    Captures physically realistic cost sensitivities so multi-objective optimization faces true
    performance-vs-cost trade-offs:
      - Higher spring rate + longer stroke => greater spring steel wire mass ($ ~ energy capacity)
      - Progressive / dual-rate helper spring => manufacturing complexity premium
      - Higher damping capacity + longer stroke + digressive blow-off valving => higher damper unit cost
      - Larger tire diameter & width => higher tire/wheel unit cost
      - Anti-roll bar addition => discrete assembly base cost + torsion bar stiffness scaling
      - Independent A-arm suspension + wider track / longer wheelbase => structural cost over solid axle
    """

    def _axle_spring_cost(ax: AxleSuspensionParams) -> float:
        sp = ax.spring
        stroke = sp.jounce_travel + sp.rebound_travel
        # Stored elastic energy capacity proxy at full jounce [J]
        e_cap = 0.5 * sp.k_linear * (stroke ** 2)
        base_each = 14.0 if ax.topology == "solid_axle" else 18.0
        rate_term = 0.045 * e_cap + 0.00035 * sp.k_linear
        prog_premium = (7.0 if sp.k_progressive > 1e5 else 0.0) + (11.0 if sp.k_helper > 0.0 else 0.0)
        return 2.0 * (base_each + rate_term + prog_premium)

    def _axle_damper_cost(ax: AxleSuspensionParams) -> float:
        dp = ax.damper
        stroke = (ax.spring.jounce_travel + ax.spring.rebound_travel) * max(ax.motion_ratio, 0.4)
        f_cap = dp.c_reb_ls * dp.v_knee_reb + dp.c_reb_ls * dp.hs_ratio_reb * 0.4
        digressive_valve_premium = 12.0 if (dp.hs_ratio_comp < 0.85 or dp.hs_ratio_reb < 0.85) else 0.0
        long_travel_monotube = 28.0 if stroke > 0.18 else (10.0 if stroke > 0.11 else 0.0)
        each = 24.0 + 95.0 * stroke + 0.014 * f_cap + digressive_valve_premium + long_travel_monotube
        return 2.0 * each

    def _axle_tire_cost(ti: TireParams) -> float:
        diam_in = (2.0 * ti.unloaded_radius) / 0.0254
        width_in = ti.width / 0.0254
        # Empirical scaling from 18x8.5-8 (~$48) up to 30x10-14 off-road (~$145)
        each = 16.0 + 1.85 * (diam_in ** 1.15) * (width_in ** 0.35) * 0.42
        return 2.0 * each

    def _arb_cost(ax: AxleSuspensionParams) -> float:
        if ax.anti_roll_bar_k <= 50.0:
            return 0.0
        return 34.0 + 0.0032 * ax.anti_roll_bar_k

    c_springs = _axle_spring_cost(cfg.front_suspension) + _axle_spring_cost(cfg.rear_suspension)
    c_dampers = _axle_damper_cost(cfg.front_suspension) + _axle_damper_cost(cfg.rear_suspension)
    c_tires = _axle_tire_cost(cfg.front_tire) + _axle_tire_cost(cfg.rear_tire)
    c_arb = _arb_cost(cfg.front_suspension) + _arb_cost(cfg.rear_suspension)

    topo_f = 95.0 if cfg.front_suspension.topology == "independent" else 40.0
    topo_r = 125.0 if cfg.rear_suspension.topology == "independent" else 55.0
    geom_steel = 65.0 * (0.5 * (cfg.track_front + cfg.track_rear)) + 38.0 * cfg.wheelbase
    c_struct = topo_f + topo_r + geom_steel

    tot = c_springs + c_dampers + c_tires + c_arb + c_struct
    return ComponentCostMetrics(
        is_assumed_parametric_cost=True,
        springs_cost_usd=round(c_springs, 2),
        dampers_cost_usd=round(c_dampers, 2),
        tires_wheels_cost_usd=round(c_tires, 2),
        anti_roll_bars_cost_usd=round(c_arb, 2),
        architecture_structural_cost_usd=round(c_struct, 2),
        total_chassis_bom_cost_usd=round(tot, 2),
    )
