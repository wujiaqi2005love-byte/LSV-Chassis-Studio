import unittest
import numpy as np

from lsvchassis.dynamics import VehicleConfig
from app.studio import (
    ARCHITECTURES,
    ROAD_PRESETS,
    ROOT,
    ExtendedChassisSpec,
    build_custom_road,
    compute_3d_load_distribution,
    evaluate_constraints_and_summary,
    simulate_batch_extended,
)
from app.studio_optim import optimize_for_load_and_road, simulate_pair_interactive


class StudioPhysicsAndOptimTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = VehicleConfig.from_yaml(ROOT / "configs/platforms/golf_cart.yaml")

    def test_eccentric_3d_payload_and_ecas_self_leveling(self):
        eccentric_loads = [
            {"x": 0.70, "y": 0.34, "z": 0.88, "mass_kg": 110.0},   # heavy left-front
            {"x": 1.55, "y": 0.30, "z": 1.25, "mass_kg": 95.0},    # high left-rear
        ]
        coil_spec = ExtendedChassisSpec(arch_front="passive_coil", arch_rear="passive_coil")
        air_spec = ExtendedChassisSpec(arch_front="air_suspension", arch_rear="air_suspension", air_auto_level=True)

        d_empty = compute_3d_load_distribution(self.base, coil_spec, [])
        d_coil = compute_3d_load_distribution(self.base, coil_spec, eccentric_loads)
        d_air = compute_3d_load_distribution(self.base, air_spec, eccentric_loads)

        # Left-biased load (+y > 0) shifts y_total > 0 and puts more load on FL & RL than FR & RR
        self.assertGreater(d_coil["y_total"], 0.05)
        self.assertGreater(d_coil["left_weight_pct"], 54.0)
        self.assertGreater(d_coil["fz_static_corners"][0], d_coil["fz_static_corners"][1])
        self.assertGreater(d_coil["fz_static_corners"][2], d_coil["fz_static_corners"][3])
        # High + eccentric load lowers SSF relative to empty vehicle
        self.assertLess(d_coil["ssf_eff"], d_empty["ssf_eff"])
        # Passive coil sags and leans statically, while ECAS air suspension self-levels to zero sag/lean
        self.assertGreater(d_coil["static_heave_mm"], 15.0)
        self.assertGreater(abs(d_coil["static_roll_deg"]), 0.5)
        self.assertAlmostEqual(d_air["static_heave_mm"], 0.0, places=6)
        self.assertAlmostEqual(d_air["static_roll_deg"], 0.0, places=6)

    def test_3d_compound_damper_angle_kinematics(self):
        loads = [{"x": 0.85, "y": 0.0, "z": 0.85, "mass_kg": 120.0}]
        vertical = ExtendedChassisSpec(angle_lat_front_deg=0.0, angle_long_front_deg=0.0, angle_lat_rear_deg=0.0, angle_long_rear_deg=0.0)
        inclined = ExtendedChassisSpec(angle_lat_front_deg=34.0, angle_long_front_deg=14.0, angle_lat_rear_deg=36.0, angle_long_rear_deg=-16.0)

        dv = compute_3d_load_distribution(self.base, vertical, loads)
        di = compute_3d_load_distribution(self.base, inclined, loads)

        # Inclined damper reduces effective motion ratio and wheel stiffness Kw ~ cos^2(theta)
        self.assertLess(di["mr0_front"], dv["mr0_front"] * 0.85)
        self.assertLess(di["kw_front"], dv["kw_front"] * 0.72)
        self.assertGreater(di["static_heave_mm"], dv["static_heave_mm"])

    def test_custom_complex_road_features(self):
        custom_road_cfg = {
            "name": "unit_test_track",
            "iso_class": "NONE",
            "roughness_scale": 0.0,
            "length_m": 30.0,
            "features": [
                {"type": "pothole", "s": 4.0, "height_mm": 90.0, "width_m": 0.8, "count": 1, "side": "left"},
                {"type": "twist", "s": 10.0, "height_mm": 80.0, "width_m": 2.4, "count": 2, "side": "alt"},
                {"type": "kerb", "s": 20.0, "height_mm": 70.0, "width_m": 3.0, "ramp_m": 0.1, "side": "right"},
            ],
        }
        road, length_m = build_custom_road(custom_road_cfg, track_width=0.95, wheelbase=1.65)
        self.assertEqual(length_m, 30.0)
        # Left pothole at s=4.35m dips negative while right stays flat
        zl_p, zr_p, *_ = road.eval_spatial(4.35)
        self.assertLess(float(zl_p), -0.05)
        self.assertAlmostEqual(float(zr_p), 0.0, places=4)
        # Twist feature at s=10.6m has opposite signs on left and right tracks
        zl_t, zr_t, *_ = road.eval_spatial(10.6)
        self.assertLess(float(zl_t) * float(zr_t), -1e-4)
        # Right kerb plateau at s=21.5m raises right track only
        zl_k, zr_k, *_ = road.eval_spatial(21.5)
        self.assertAlmostEqual(float(zl_k), 0.0, places=4)
        self.assertGreater(float(zr_k), 0.065)

    def test_four_suspension_architectures_and_pair_simulation(self):
        loads = [{"x": 0.82, "y": 0.22, "z": 0.86, "mass_kg": 85.0}, {"x": 1.48, "y": -0.20, "z": 0.80, "mass_kg": 75.0}]
        road, length_m = build_custom_road(ROAD_PRESETS["proving_ground"], track_width=0.93, wheelbase=self.base.wheelbase)
        items = []
        for arch in ARCHITECTURES:
            sp = ExtendedChassisSpec(arch_front=arch, arch_rear=arch, angle_lat_front_deg=18.0, angle_lat_rear_deg=20.0)
            dist = compute_3d_load_distribution(self.base, sp, loads)
            items.append((self.base, sp, dist))
        outs = simulate_batch_extended(items, road, 4.8, length_m / 4.8)
        self.assertEqual(len(outs), 4)
        by_arch = {}
        for (c, sp, d), o in zip(items, outs):
            self.assertTrue(np.isfinite(o["states"]).all())
            self.assertTrue(np.isfinite(o["fz"]).all())
            by_arch[sp.arch_front] = evaluate_constraints_and_summary(c, sp, d, o, 4.8, road=road)

        # Active EM reduces dynamic roll relative to passive coil on asymmetric proving ground
        self.assertLess(by_arch["active_em"]["max_roll_deg"], by_arch["passive_coil"]["max_roll_deg"])
        # Air suspension reduces bump-stop shock peak relative to sagging baseline coil
        self.assertLess(by_arch["air_suspension"]["peak_acc"], by_arch["passive_coil"]["peak_acc"])

        pair = simulate_pair_interactive(
            {
                "platform": "golf_cart",
                "loads": loads,
                "road": ROAD_PRESETS["twist_moguls"],
                "carA": {"arch": "passive_coil", "angle_lat_front_deg": 10},
                "carB": {"arch": "active_em", "angle_lat_front_deg": 24},
            }
        )
        self.assertEqual(len(pair["cars"]), 2)
        self.assertEqual(len(pair["cars"][0]["trace"]["frames"][0]), 26)

    def test_load_and_road_optimizer(self):
        loads = [
            {"x": 0.78, "y": 0.25, "z": 0.88, "mass_kg": 90.0},
            {"x": 1.54, "y": -0.28, "z": 0.84, "mass_kg": 110.0},
        ]
        res = optimize_for_load_and_road(
            "golf_cart",
            loads,
            ROAD_PRESETS["proving_ground"],
            arch_mode="auto_compare",
            optimize_angles=True,
            goal="balanced",
        )
        self.assertGreaterEqual(res["total_evaluated"], 80)
        self.assertGreater(res["feasible_count"], 0)
        self.assertGreaterEqual(len(res["cars"]), 3)
        base_m = res["cars"][0]["trace"]["metrics"]
        best_m = res["cars"][1]["trace"]["metrics"]
        self.assertTrue(res["cars"][1]["feasible"])
        self.assertLess(best_m["wk_rms"], base_m["wk_rms"])
        self.assertLess(best_m["peak_acc"], base_m["peak_acc"])


if __name__ == "__main__":
    unittest.main()
