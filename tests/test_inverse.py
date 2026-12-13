import unittest,json
from app.inverse import *
from app.inverse_report import report,picked,OUT
from lsvchassis.accelerated.batch import evaluate_batch

class InverseTests(unittest.TestCase):
    def setUp(self):
        self.q,self.base,self.p=parse(PRESETS['golf_cart'])
    def test_validate(self):
        for kwargs in (dict(mass=50),dict(mass=-1),dict(payload=-1),dict(comfort=float('nan')),dict(comfort=True),
                       dict(speed=0),dict(speed=50),dict(budget=0),dict(road='F'),dict(platform='../not-a-car')):
            with self.assertRaises(ValueError):parse(dict(self.q,**kwargs))
    def test_physics(self):
        _,c,p=parse(dict(self.q,mass=530,payload=180,speed=18,road='B'))
        self.assertEqual(c.with_load_fraction(1)['m_total'],710)
        self.assertEqual(c.with_load_fraction(.5)['m_total'],620)
        self.assertEqual(p.cruise_speed_fraction*c.max_speed_kmh,18)
        self.assertEqual(p.road_class,'B')
        self.assertEqual(self.p.road_class,'C')
    def test_design_parameters(self):
        c=design(self.base,np.linspace(0,1,DIM))
        self.assertNotAlmostEqual(c.track_front/self.base.track_front,c.track_rear/self.base.track_rear)
        self.assertNotEqual(c.front_tire.width,self.base.front_tire.width)
        self.assertNotEqual(c.front_tire.unloaded_radius,self.base.front_tire.unloaded_radius)
        self.assertNotEqual(c.rear_tire.k_vertical,self.base.rear_tire.k_vertical)
        self.assertNotEqual(c.front_suspension.damper.v_knee_reb,self.base.front_suspension.damper.v_knee_reb)
        with self.assertRaises(ValueError):design(self.base,np.ones(DIM)*1.1)
    def test_custom_profile_does_not_change_default_solver(self):
        a=batch([self.base],self.p,42)[0]
        b=evaluate_batch([self.base],42,'cpp')[0]
        np.testing.assert_allclose(a.objectives,b.objectives,rtol=1e-9)
        np.testing.assert_allclose(a.constraints,b.constraints,rtol=1e-9)
        _,c,p=parse(dict(self.q,speed=15,road='B'))
        v=batch([c],p,42)[0]
        self.assertNotAlmostEqual(a.objectives[0],v.objectives[0])
    def test_worst_case_gate(self):
        rec={'runs':[dict(seed=i,wk=[.25,.3,.4],objectives=[.3,0,.1,0,0,900],peak=5,constraints=[0]*9) for i in SEEDS]}
        self.assertTrue(summarize(rec,self.q)['ok'])
        rec['runs'][4]['wk'][2]=.9
        rec['runs'][3]['constraints'][7]=.01
        self.assertEqual(summarize(rec,self.q)['fail'],['C8','舒适性'])
        rec['runs']=rec['runs'][:1]
        self.assertFalse(summarize(rec,self.q)['ok'])
    def test_frozen_cases(self):
        for pid in PRESETS:
            d=json.loads((OUT/pid/'result.json').read_text())
            self.assertEqual(len({r['id'] for r in d['records']}),40)
            for r in d['records']:
                self.assertEqual(r['ok'],summarize(r.copy(),d['request'])['ok'])
            for r in picked(d)[1:]:
                self.assertTrue(r['front'])
                c=VehicleConfig.from_yaml(OUT/pid/(r['id']+'.yaml'))
                self.assertEqual(encode(c,None,'check')['id'],r['id'])
                self.assertIn(r['id'],report(d))
    def test_empty(self):
        d=json.loads((OUT/'infeasible/result.json').read_text())
        self.assertEqual(d['selected'],[])
        self.assertIn('未找到',report(d))
        self.assertFalse(any(r['ok'] for r in d['records']))
