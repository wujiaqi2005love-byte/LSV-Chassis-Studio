import unittest
from pathlib import Path
import shutil
import numpy as np

from lsvchassis.accelerated.batch import simulate, evaluate_batch
from lsvchassis.dynamics import VehicleConfig
from lsvchassis.metrics import ChassisPerformanceEvaluator


@unittest.skipUnless(shutil.which("c++"), "host compiler unavailable")
class SolverTest(unittest.TestCase):
    def test_three_scenarios(self):
        for pid in ("golf_cart","beach_buggy"):
            path = Path(__file__).resolve().parents[1]/"configs/platforms"/f"{pid}.yaml"
            cfg = VehicleConfig.from_yaml(path)
            ev = ChassisPerformanceEvaluator.for_config(cfg)
            stages = ev.l2_stages(cfg,.5,42)
            request = next(stages)
            for index in range(3):
                model,end,dt,x0 = request
                # Short trajectories for solver regression, full time windows for metrics.
                duration = min(end,.65)
                subset = (model,duration,dt,x0)
                ref = model.simulate((0,duration),dt=dt,x0=x0,method="RK4_FIXED")
                if index<2:
                    result = next(simulate([subset],"cpp"))
                    np.testing.assert_allclose(result.states,ref.states,rtol=1e-7,atol=1e-9)
                    request = stages.send(next(simulate([request],"cpp")))
                else:
                    for out in simulate([subset,subset],"cpp"):
                        for k,v in out.outputs.items():
                            np.testing.assert_allclose(v,ref.outputs[k],rtol=1e-6,atol=1e-7)

    def test_empty(self):
        with self.assertRaises(ValueError):
            evaluate_batch([])
