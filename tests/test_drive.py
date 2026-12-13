import unittest
from app.drive import *
class DriveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base=VehicleConfig.from_yaml(ROOT/'configs/platforms/golf_cart.yaml')
        cls.car=car_data(cls.base,'test','test',42,None,None,'',{})
    def test_frames(self):
        for random,obs in self.car['runs']:
            for run in (random,obs):
                f=np.array(run['frames'])
                self.assertEqual(f.shape[1],17)
                self.assertTrue(np.all(np.diff(f[:,0])>0))
                self.assertAlmostEqual(f[-1,0],run['duration'],6)
                np.testing.assert_allclose(f[:,9:13].max(0),run['maxJ'],atol=1e-6)
                np.testing.assert_allclose(f[:,13:17].min(0),run['minF'],atol=1e-6)
                self.assertAlmostEqual(abs(f[:,8]).max(),run['maxAcc'],6)
    def test_custom_road(self):
        c=car_data(self.base,'a','b',999,{'ride':-99},None,'',dict(road_class='B',obstacle_height_m=.062,obstacle_speed_mps=4.))
        self.assertIsNone(c['checks'])
        self.assertNotEqual(c['avg'],self.car['avg'])
        self.assertEqual(c['runs'][1][1]['v'],4.)
        self.assertEqual(c['height'],.062)
    def test_axle_delay(self):
        run=self.car['runs'][1][1]
        f=np.array(run['frames'])
        before=f[:,0]<(1.5+self.base.wheelbase-.25)/run['v']
        self.assertGreater(np.max(np.abs(f[before,4:6])),.01)
        # Rear motion before contact is possible via coupling. Verify rear input directly.
        ev=ChassisPerformanceEvaluator.for_config(self.base)
        g=ev.l2_stages(self.base,.5,42)
        req=next(g)
        model=g.send(next(simulate([req],'cpp')))[0]
        times=np.linspace(0,run['duration'],1000)
        front=model._eval_4corner_road(times)[0][:,:2]
        rear=model._eval_4corner_road(times+self.base.wheelbase/run['v'])[0][:,2:]
        np.testing.assert_allclose(front,rear,atol=1e-10)
    def test_guard(self):
        with self.assertRaises(ValueError):
            car_data(self.base,'a','b',42,{'ride':-99},None,'',{})
