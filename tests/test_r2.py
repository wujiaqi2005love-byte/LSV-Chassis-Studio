import unittest,tempfile,shutil,csv
from pathlib import Path
from app.intake import ROOT,build

class Intake(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path=Path(temp.name)/'case'
        shutil.copytree(ROOT/'intake/example',self.path)
    def change(self,file,key,value):
        path=self.path/(file+'.csv')
        with path.open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
        rows[0][key]=value
        with path.open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        with self.assertRaises(ValueError):build(self.path)
    def test_demo(self):
        car,fit,r=build(self.path)
        self.assertTrue(car.is_assumed_placeholder)
        self.assertAlmostEqual(car.curb_mass,500)
        self.assertAlmostEqual(car.front_suspension.damper.c_comp_ls,950,delta=.01)
        self.assertAlmostEqual(car.front_tire.k_pressure_coeff,58000)
        self.assertEqual(r['source'],'DEMO')
    def test_air(self):self.change('axles','pressure_bar','2.8')
    def test_sign(self):self.change('damper','force_N','99')
    def test_nonfinite(self):self.change('vehicle','front_axle_kg','nan')
    def test_source(self):self.change('vehicle','source','PHYSICAL-TEST')
    def test_bad_columns(self):self.change('tire','stiffness_N_mm','')
    def test_axle(self):self.change('axles','axle','rear')
