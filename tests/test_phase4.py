import unittest
from itertools import combinations

import numpy as np
import pandas as pd

from lsvchassis.data.simulation import validate, VERSION, OUTPUTS
from lsvchassis.doe.design import FACTORS
from lsvchassis.doe.sensitivity import designs, effects, indices, intervals, morris, paired_design
from lsvchassis.metrics import CONSTRAINT_NAMES


class Phase4(unittest.TestCase):
    def test_ishigami(self):
        x = paired_design(3, 15, 42)*2*np.pi - np.pi
        a, b, c = x.transpose(2, 0, 1)
        y = np.sin(a)*(1+.1*c**4) + 7*np.sin(b)**2
        np.testing.assert_allclose(indices(y[...,None])[:,:,0],
                                   [[.3139,.4424,0],[.5576,.4424,.2437]], atol=.005)

    def test_morris(self):
        paths = morris(12, 8, 17)
        w = np.arange(-6,6)
        mu, sd = effects(paths, (paths @ w)[...,None])
        np.testing.assert_allclose(mu[:,0], abs(w), atol=1e-12)
        np.testing.assert_allclose(sd, 0, atol=1e-12)

    def test_orthogonal(self):
        for power in (3,4):
            batches = designs(12,power,23)
            for x in batches.values():
                self.assertEqual(x.shape, (3**power,12))
            for i,j in combinations(range(12),2):
                cells = np.unique(batches[f"L{3**power}"][:,[i,j]], axis=0, return_counts=True)[1]
                self.assertEqual(len(cells),9)
                np.testing.assert_array_equal(cells, 3**(power-2))

    def test_paired_bootstrap(self):
        y = paired_design(2, 8, 8)[:,:,:1]
        lo, hi = intervals(y, 100, 3)
        np.testing.assert_array_equal(lo[:,1], 0)
        np.testing.assert_array_equal(hi[:,1], 0)
        self.assertTrue((lo[:,0] < 1).all() and (hi[:,0] > 1).all())
        self.assertTrue(np.isnan(indices(y*0)).all())

    def test_schema(self):
        row = dict.fromkeys((*FACTORS,*OUTPUTS,*CONSTRAINT_NAMES), 0.)
        row.update(platform="golf_cart", schema=VERSION, batch="MC", row=0, provenance="SIM-L1")
        validate(pd.DataFrame([row]))
        for key, value in [("provenance","PHYSICAL-TEST"), ("CV",1), ("track",1.1),
                           ("pressure_f",np.nan), ("platform","unknown")]:
            with self.assertRaises(ValueError):
                validate(pd.DataFrame([{**row,key:value}]))
        with self.assertRaises(ValueError):
            validate(pd.DataFrame([row,row]))
