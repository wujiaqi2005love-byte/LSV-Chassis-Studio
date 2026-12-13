import unittest
from app.catalog import ROOT,prepare,screen,rows,assemble,error_study

class CatalogueTests(unittest.TestCase):
    def setUp(self):
        self.path=ROOT/'catalog/example'
        self.car,_,_,self.spec=prepare(self.path)
        self.parts=rows(self.path,'parts')
    def test_profiles(self):
        a,r=screen(self.parts,self.spec,'DEMO')
        self.assertEqual([len(a['front']),len(a['rear']),len(r)],[4,4,2])
        before=self.car.front_suspension.spring.k_linear
        car=assemble(self.car,[a['front'][0],a['rear'][1]])
        self.assertEqual(self.car.front_suspension.spring.k_linear,before)
        self.assertAlmostEqual(car.front_suspension.spring.k_linear,13900)
        self.assertEqual(car.rear_suspension.damper.c_reb_ls,1796)
    def test_installation(self):
        self.parts[0].update(closed_mm=231,open_mm=315,mount='OTHER',stock=1.)
        a,r=screen(self.parts,self.spec,'DEMO')
        self.assertEqual(len(r[0]['reasons']),4)
    def test_provenance(self):
        with self.assertRaises(ValueError):screen(self.parts,self.spec,'USER_INPUT')
    def test_duplicate(self):
        with self.assertRaises(ValueError):screen(self.parts+self.parts,self.spec,'DEMO')
    def test_no_data(self):
        self.assertIsNone(error_study([],[],'DEMO'))
    def test_held_out(self):
        obs=rows(self.path,'observations')
        pairs=[dict(id=o['pair_id'],mean=[.4]) for o in obs]
        a=error_study(obs,pairs,'DEMO')
        obs[-1]['seat_wk_m_s2']+=.5
        b=error_study(obs,pairs,'DEMO')
        self.assertEqual(a['offset'],b['offset'])
        self.assertNotEqual(a['after'],b['after'])
        obs[-1]['batch']=obs[0]['batch']
        with self.assertRaises(ValueError):error_study(obs,pairs,'DEMO')
    def test_leak(self):
        obs=rows(self.path,'observations')
        pairs=[dict(id=o['pair_id'],mean=[.4]) for o in obs]
        obs[-1]['pair_id']=obs[0]['pair_id']
        with self.assertRaises(ValueError):error_study(obs,pairs,'DEMO')
