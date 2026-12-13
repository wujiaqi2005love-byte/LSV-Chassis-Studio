"""Unified first-principles vehicle dynamics modelling package (Phase 2)."""
from lsvchassis.dynamics.base import CORNERS, DynamicsModel, GRAVITY, SimulationResult, rk4_integrate
from lsvchassis.dynamics.framework import FidelityEvaluation, UnifiedChassisSimulator
from lsvchassis.dynamics.full_vehicle_l2 import DriverControls, FullVehicle14DOFL2
from lsvchassis.dynamics.full_vertical_7dof import FullVehicle7DOFVertical
from lsvchassis.dynamics.half_car_pitch import HalfCarModalSummary, HalfCarPitchModel
from lsvchassis.dynamics.parameters import (
    AxleSuspensionParams,
    DamperParams,
    SoilParams,
    SpringParams,
    TireParams,
    VehicleConfig,
)
from lsvchassis.dynamics.planar_handling import (
    BicycleHandlingSummary,
    LinearBicycleModel,
    ackermann_wheel_steers,
    evaluate_axle_braking_balance,
)
from lsvchassis.dynamics.quarter_car import QuarterCarL0Analytical, QuarterCarModel
from lsvchassis.dynamics.road import (
    ISO_8608_GD_N0,
    RoadProfile,
    generate_iso8608_profile,
    generate_kerb_step_profile,
    generate_sand_ripples_profile,
    generate_speed_hump_profile,
    iso8608_psd_spatial,
    iso8608_psd_temporal,
)
from lsvchassis.dynamics.roll_dynamics import RollPlaneAnalyticalSummary, RollPlaneModel, axle_roll_rate_linear
from lsvchassis.dynamics.suspension import (
    corner_suspension_wheel_force,
    corner_wheel_rate_linear,
    damper_component_force,
    spring_component_force,
)
from lsvchassis.dynamics.terramechanics import (
    SOIL_PRESETS,
    SoftSoilWheelResult,
    evaluate_soft_soil_wheel,
    solve_wheel_sinkage,
)
from lsvchassis.dynamics.tire import (
    compute_wheel_slips,
    dugoff_forces,
    effective_mu_and_stiffness,
    magic_formula_forces,
    tire_vertical_force,
)
from lsvchassis.dynamics.vertical_1dof import SingleDOFAnalyticalSummary, SingleDOFSprungModel

__all__ = [
    "CORNERS",
    "GRAVITY",
    "DynamicsModel",
    "SimulationResult",
    "rk4_integrate",
    "SpringParams",
    "DamperParams",
    "AxleSuspensionParams",
    "TireParams",
    "SoilParams",
    "VehicleConfig",
    "ISO_8608_GD_N0",
    "RoadProfile",
    "iso8608_psd_spatial",
    "iso8608_psd_temporal",
    "generate_iso8608_profile",
    "generate_kerb_step_profile",
    "generate_sand_ripples_profile",
    "generate_speed_hump_profile",
    "SingleDOFAnalyticalSummary",
    "SingleDOFSprungModel",
    "QuarterCarL0Analytical",
    "QuarterCarModel",
    "HalfCarModalSummary",
    "HalfCarPitchModel",
    "RollPlaneAnalyticalSummary",
    "RollPlaneModel",
    "axle_roll_rate_linear",
    "FullVehicle7DOFVertical",
    "BicycleHandlingSummary",
    "LinearBicycleModel",
    "ackermann_wheel_steers",
    "evaluate_axle_braking_balance",
    "DriverControls",
    "FullVehicle14DOFL2",
    "FidelityEvaluation",
    "UnifiedChassisSimulator",
    "spring_component_force",
    "damper_component_force",
    "corner_wheel_rate_linear",
    "corner_suspension_wheel_force",
    "tire_vertical_force",
    "effective_mu_and_stiffness",
    "magic_formula_forces",
    "dugoff_forces",
    "compute_wheel_slips",
    "SOIL_PRESETS",
    "SoftSoilWheelResult",
    "solve_wheel_sinkage",
    "evaluate_soft_soil_wheel",
]
