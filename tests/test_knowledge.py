import unittest,copy,tempfile,shutil
from pathlib import Path
from app.knowledge import index,neighbors,read,condition_plan,checked
from app.r7 import OUT,plan_request,PRESETS

class KnowledgeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases,_=index(demo=True)
        cls.key=next(k for k,c in cls.cases.items() if c['cal'])
        cls.c=cls.cases[cls.key]
        cls.data=read(OUT/'demo/result.json')

    def test_no_transfer_from_demo_to_new(self):
        q,car,*_=plan_request(self.cases,'new',PRESETS['golf_cart'])
        ns=neighbors(self.cases,car,q,'SIM')
        self.assertEqual(len(ns),4)
        self.assertEqual(ns[0]['distance'],0)
        self.assertNotIn(self.key,[r['key'] for r in ns])

    def test_calibrated_mass_locked(self):
        with self.assertRaises(ValueError):
            plan_request(self.cases,self.key,PRESETS['golf_cart'])

    def test_index_dedup_and_integrity(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for n in ['a','b','bad']:
                shutil.copytree(self.c['folder'],root/'twin'/n)
            (root/'twin/bad/calibration.json').write_text('{}')
            cases,skipped=index(root)
            self.assertEqual(list(cases),[self.key])
            self.assertEqual(len(skipped),2)

    def test_no_holdout_response_in_plan(self):
        q,car,cal,*_=plan_request(self.cases,self.key,None)
        other=copy.deepcopy(cal)
        for r in other['runs']:
            if r['split']=='test':r['wk'][0]=1e6
        a=condition_plan(q,cal,car.max_speed_kmh)
        self.assertEqual(a,condition_plan(q,other,car.max_speed_kmh))
        self.assertEqual(len({(x['speed'],x['load']) for x in a}),3)
        for x in a:
            self.assertGreater(x['reduction'],0)
            self.assertLess(x['reduction'],1)
            self.assertNotIn((x['speed'],x['load']),[(r['kmh'],r['load']) for r in cal['runs']])

    def test_prior_and_empty_case(self):
        q=PRESETS['golf_cart']
        self.assertIsNone(condition_plan(q,None,24)[0]['bias'])
        history=[(self.c['cal']['runs'][0],.1)]
        self.assertIsNotNone(condition_plan(q,None,24,history)[0]['bias'])

    def test_bo_and_recheck(self):
        d=self.data
        self.assertEqual(len(d['records']),24)
        self.assertEqual(len(set(r['id'] for r in d['records'])),24)
        self.assertEqual(len(d['r7']['acquisitions']),12)
        self.assertEqual(d['r7']['training'],200)
        self.assertEqual(len(d['r7']['cv']),4)
        self.assertTrue(d['selected'])
        for r in d['records']:
            if r['id'] in d['selected']:
                self.assertTrue(r['ok'] and len(r['runs'])==5)
                self.assertLessEqual(max(r['worst']),1e-9)
                self.assertLessEqual(r['corrected_wk'],d['r7']['target']['comfort'])
                self.assertEqual(r['ride'],r['spread']['max'])
        folder=OUT/'demo'
        checked(folder,read(folder/'manifest.json')['files'])
