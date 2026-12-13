import unittest
import numpy as np
from lsvchassis.surrogates.models import classification, metrics, Emulator, calibrate


class Phase5(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.x = rng.uniform(size=(24,12))
        self.low = rng.normal(size=(24,15))

    def test_signed_constraints(self):
        truth = np.full((4,15),-1.)
        truth[2:,6] = .1
        pred = truth[[0,2,1,3]]
        self.assertEqual(classification(truth,pred),dict(test=4,feasible=2,predicted=2,
                                                        false_pass=1,false_reject=1))

    def test_constant_and_coverage(self):
        y = np.array([[1.,0],[1.,2.]])
        m = metrics(y, y+[0,1], np.array([1,.5]))
        self.assertTrue(np.isnan(m["r2"][0]))
        np.testing.assert_allclose(m["r2"][1],0)
        np.testing.assert_array_equal(m["coverage"],[1,0])

    def test_paired_residual_and_scale(self):
        for name,scale in [("AR1GP",2.5),("ResidualGP",1.)]:
            high = self.low*scale+4.
            model = Emulator(name,1).fit(self.x[:20],self.low[:20],high[:20])
            mean,_ = model.predict(self.x[20:],self.low[20:])
            np.testing.assert_allclose(mean,high[20:],atol=1e-10)

    def test_baseline_calibration(self):
        sigma = calibrate("L1",2,self.x,self.low,self.low+.25)
        np.testing.assert_allclose(sigma,.25)

    def test_blind_models_ignore_l1(self):
        model = Emulator("RSM",4).fit(self.x,self.low,self.low)
        np.testing.assert_allclose(model.predict(self.x,self.low)[0],
                                   model.predict(self.x,self.low*4)[0])
