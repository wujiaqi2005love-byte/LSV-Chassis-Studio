"""Unified multi-fidelity vehicle dynamics simulation facade (L0 -> L1 -> L2).

Encapsulates all Phase 2 sub-models behind a single consistent API for downstream
Phase 3 performance metrics, Phase 4 DoE generation, Phase 5 multi-fidelity surrogates,
and Phase 6–7 multi-objective chassis optimization.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional
import math
import numpy as np

from lsvchassis.data.provenance import Provenance
from lsvchassis.dynamics.base import SimulationResult
from lsvchassis.dynamics.full_vehicle_l2 import DriverControls, FullVehicle14DOFL2
from lsvchassis.dynamics.full_vertical_7dof import FullVehicle7DOFVertical
from lsvchassis.dynamics.half_car_pitch import HalfCarPitchModel
from lsvchassis.dynamics.parameters import VehicleConfig
from lsvchassis.dynamics.planar_handling import LinearBicycleModel, evaluate_axle_braking_balance
from lsvchassis.dynamics.quarter_car import QuarterCarModel
from lsvchassis.dynamics.road import (
    RoadProfile,
    generate_iso8608_profile,
    generate_speed_hump_profile,
)
from lsvchassis.dynamics.roll_dynamics import RollPlaneModel
from lsvchassis.dynamics.terramechanics import evaluate_soft_soil_wheel


@dataclass
class FidelityEvaluation:
    platform_id: str
    fidelity: str
    provenance: Provenance
    load_fraction: float
    metrics: Dict[str, float]


class UnifiedChassisSimulator:
    """Multi-fidelity orchestrator wrapping L0 closed-form, L1 linear spectral, and L2 nonlinear ODE models."""

    def __init__(self, cfg: VehicleConfig) -> None:
        self.cfg = cfg

    @classmethod
    def from_platform_yaml(cls, yaml_path: str | Path) -> "UnifiedChassisSimulator":
        return cls(VehicleConfig.from_yaml(yaml_path))

    def evaluate_l0(self, load_fraction: float = 0.5, road_class: str = "C", speed_mps: Optional[float] = None) -> FidelityEvaluation:
        """Microsecond-scale closed-form physics evaluation (L0)."""
        v = (0.75 * self.cfg.max_speed_kmh / 3.6) if speed_mps is None else float(speed_mps)
        qc_f = QuarterCarModel.from_vehicle_config(self.cfg, "front", load_fraction, nonlinear=False, speed_mps=v)
        qc_r = QuarterCarModel.from_vehicle_config(self.cfg, "rear", load_fraction, nonlinear=False, speed_mps=v)
        s_f = qc_f.analytical_l0_iso8608(road_class=road_class, speed_mps=v)
        s_r = qc_r.analytical_l0_iso8608(road_class=road_class, speed_mps=v)

        hc = HalfCarPitchModel(self.cfg, load_fraction=load_fraction, nonlinear=False, speed_mps=v).modal_summary()
        rp = RollPlaneModel(self.cfg, load_fraction=load_fraction, nonlinear=False).analytical_summary()
        bc = LinearBicycleModel(self.cfg, load_fraction=load_fraction, speed_mps=v).analytical_summary()
        brk = evaluate_axle_braking_balance(self.cfg, load_fraction=load_fraction, mu_surface=0.80)

        metrics: Dict[str, float] = {
            "f_sprung_front_hz": s_f.f_sprung_hz,
            "f_sprung_rear_hz": s_r.f_sprung_hz,
            "freq_ratio_rear_to_front": s_r.f_sprung_hz / max(s_f.f_sprung_hz, 1e-6),
            "zeta_front": s_f.damping_ratio_sprung,
            "zeta_rear": s_r.damping_ratio_sprung,
            "dynamic_index": hc.dynamic_index,
            "rms_acc_front_mps2": s_f.rms_sprung_acc_mps2,
            "rms_acc_rear_mps2": s_r.rms_sprung_acc_mps2,
            "rms_dyn_load_ratio_front": s_f.rms_dynamic_tire_load_n / max(s_f.static_tire_load_n, 1.0),
            "ssf_mean": rp.ssf_mean,
            "roll_gradient_deg_per_g": rp.roll_gradient_deg_per_g,
            "quasi_static_rollover_g": rp.quasi_static_rollover_ay_g,
            "understeer_deg_per_g": bc.understeer_gradient_deg_per_g,
            "yaw_damping_ratio": bc.yaw_damping_ratio,
            "braking_front_locks_first": brk["front_locks_first_stable"],
        }
        if self.cfg.soil.is_deformable:
            props = self.cfg.with_load_fraction(load_fraction)
            sw_r = evaluate_soft_soil_wheel(0.5 * props["F_zr_static"], 0.20, 0.0, self.cfg.rear_tire, self.cfg.soil)
            metrics["soft_soil_sinkage_rear_mm"] = 1000.0 * sw_r.sinkage_m
            metrics["soft_soil_drawbar_pull_rear_corner_n"] = sw_r.drawbar_pull_n

        return FidelityEvaluation(
            platform_id=self.cfg.platform_id,
            fidelity="L0",
            provenance=Provenance.SIM_L0,
            load_fraction=load_fraction,
            metrics=metrics,
        )

    def evaluate_l1(self, load_fraction: float = 0.5, road_class: str = "C", speed_mps: Optional[float] = None) -> FidelityEvaluation:
        """Millisecond-scale linear 7-DOF spectral + linear bicycle evaluation (L1)."""
        v = (0.75 * self.cfg.max_speed_kmh / 3.6) if speed_mps is None else float(speed_mps)
        m7 = FullVehicle7DOFVertical(self.cfg, load_fraction=load_fraction, nonlinear=False, speed_mps=v)
        rms7 = m7.frequency_domain_rms_iso8608(road_class=road_class, speed_mps=v, n_freq=1200)
        modes = m7.modal_frequencies_hz()
        bc = LinearBicycleModel(self.cfg, load_fraction=load_fraction, speed_mps=v).analytical_summary()
        rp = RollPlaneModel(self.cfg, load_fraction=load_fraction, nonlinear=False).analytical_summary()

        metrics = dict(rms7)
        metrics["lowest_body_mode_hz"] = float(modes[0])
        metrics["highest_wheelhop_mode_hz"] = float(modes[-1])
        metrics["understeer_deg_per_g"] = bc.understeer_gradient_deg_per_g
        metrics["roll_gradient_deg_per_g"] = rp.roll_gradient_deg_per_g
        metrics["ssf_mean"] = rp.ssf_mean
        return FidelityEvaluation(
            platform_id=self.cfg.platform_id,
            fidelity="L1",
            provenance=Provenance.SIM_L1,
            load_fraction=load_fraction,
            metrics=metrics,
        )

    def simulate_l2_obstacle(
        self,
        load_fraction: float = 0.5,
        hump_height_m: float = 0.06,
        hump_width_m: float = 0.50,
        speed_mps: Optional[float] = None,
        asymmetric: bool = False,
        dt: float = 0.002,
    ) -> SimulationResult:
        """Run nonlinear 7-DOF L2 simulation over a discrete speed hump."""
        v = (0.60 * self.cfg.max_speed_kmh / 3.6) if speed_mps is None else float(speed_mps)
        road = generate_speed_hump_profile(
            height_m=hump_height_m,
            width_m=hump_width_m,
            s_start=1.5,
            total_length_m=max(16.0, 1.5 + self.cfg.wheelbase + 3.5 * v),
            asymmetric_one_side=asymmetric,
        )
        m7 = FullVehicle7DOFVertical(self.cfg, load_fraction=load_fraction, nonlinear=True, road=road, speed_mps=v, use_enveloping=True)
        t_end = (1.5 + self.cfg.wheelbase + 2.5 * v) / max(v, 0.5)
        return m7.simulate((0.0, min(t_end, 6.0)), dt=dt, method="RK45")

    def simulate_l2_jturn(
        self,
        load_fraction: float = 1.0,
        speed_mps: Optional[float] = None,
        max_steer_deg: float = 10.0,
        t_end: float = 4.5,
        dt: float = 0.004,
    ) -> SimulationResult:
        """Run coupled 14-DOF nonlinear L2 step/ramp J-turn handling & dynamic rollover evaluation."""
        v = (0.85 * self.cfg.max_speed_kmh / 3.6) if speed_mps is None else float(speed_mps)
        steer_rad = math.radians(max_steer_deg)

        def _steer(t: float) -> float:
            if t < 0.5:
                return 0.0
            u = min(1.0, (t - 0.5) / 0.35)
            return steer_rad * (u * u * (3.0 - 2.0 * u))

        ctrl = DriverControls(steer_rad_fn=_steer, target_speed_mps=v)
        m14 = FullVehicle14DOFL2(self.cfg, load_fraction=load_fraction, controls=ctrl)
        return m14.simulate((0.0, t_end), x0=m14.initial_state(v), dt=dt, method="RK4_FIXED")

    def evaluate_l2_suite(
        self,
        load_fraction: float = 0.5,
        road_class: str = "C",
        seed: int = 42,
    ) -> FidelityEvaluation:
        """Run standard L2 dynamic test suite (random road + discrete obstacle + J-turn) and summarize scalar metrics."""
        v_ride = 0.75 * self.cfg.max_speed_kmh / 3.6
        road_rand = generate_iso8608_profile(
            length_m=max(60.0, v_ride * 10.0),
            ds=0.02,
            road_class=road_class,
            track_width=0.5 * (self.cfg.track_front + self.cfg.track_rear),
            seed=seed,
        )
        m7_rand = FullVehicle7DOFVertical(self.cfg, load_fraction=load_fraction, nonlinear=True, road=road_rand, speed_mps=v_ride)
        res_rand = m7_rand.simulate((0.0, 8.0), dt=0.0025, method="RK4_FIXED")

        # Discard initial 1.0 s ramp transient
        mask = res_rand.t >= 1.0
        rms_acc = float(np.sqrt(np.mean(res_rand.outputs["a_s"][mask] ** 2)))
        rms_pitch = float(np.sqrt(np.mean(res_rand.outputs["pitch_deg"][mask] ** 2)))
        rms_roll = float(np.sqrt(np.mean(res_rand.outputs["roll_deg"][mask] ** 2)))
        liftoff_frac = float(np.mean(res_rand.outputs["liftoff_FL"][mask]))

        res_hump = self.simulate_l2_obstacle(load_fraction=load_fraction)
        peak_hump_acc = float(np.max(np.abs(res_hump.outputs["a_s"])))
        peak_jounce_mm = 1000.0 * float(
            max(np.max(res_hump.outputs["jounce_FL"]), np.max(res_hump.outputs["jounce_RL"]))
        )

        res_jt = self.simulate_l2_jturn(load_fraction=load_fraction)
        peak_ltr = float(np.max(res_jt.outputs["abs_LTR"]))
        peak_roll_deg = float(np.max(np.abs(res_jt.outputs["roll_deg"])))
        peak_ay = float(np.max(np.abs(res_jt.outputs["a_y"])))

        metrics: Dict[str, Any] = {
            "rms_cg_acc_mps2": rms_acc,
            "rms_pitch_deg": rms_pitch,
            "rms_roll_deg": rms_roll,
            "liftoff_fraction_fl": liftoff_frac,
            "hump_peak_acc_mps2": peak_hump_acc,
            "hump_peak_jounce_mm": peak_jounce_mm,
            "jturn_peak_ltr": peak_ltr,
            "jturn_peak_roll_deg": peak_roll_deg,
            "jturn_peak_ay_mps2": peak_ay,
        }
        return FidelityEvaluation(
            platform_id=self.cfg.platform_id,
            fidelity="L2",
            provenance=Provenance.SIM_L2,
            load_fraction=load_fraction,
            metrics=metrics,
        )
