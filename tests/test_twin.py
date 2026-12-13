import unittest, tempfile, shutil, json
from pathlib import Path
from unittest.mock import patch
import numpy as np
from app.r6 import execute,DEMO,OUT,upload,digest
from app.twin import calibrate,build,load_runs,identify,FILES
from app.inverse import encode,VehicleConfig
from scripts.twin_demo import TRUTH

class TwinTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.car,cls.d,_=calibrate(DEMO)

    def test_known_parameters(self):
        d=self.d
        self.assertFalse(d['issues'])
        np.testing.assert_allclose(d['fit']['scales'],TRUTH,atol=.015)
        self.assertGreater(d['bias'],0)
        for r in d['runs']:
            if r['split']=='test':
                self.assertTrue(np.all(np.array(r['rmse'][1])<r['rmse'][0]))
                self.assertLess(abs(r['wk'][3]-r['wk'][0]),abs(r['wk'][1]-r['wk'][0]))

    def test_reject_test_for_training(self):
        with self.assertRaises(ValueError):identify(self.car,load_runs(DEMO,self.car),None)

    def test_corrupt_validation_blocks_search_without_changing_fit(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/'input'
            shutil.copytree(DEMO,folder)
            f=folder/'telemetry.csv'
            lines=f.read_text().splitlines()
            for i,line in enumerate(lines):
                row=line.split(',')
                if row[0]=='DEMO4':
                    row[4]=str(-float(row[4]))
                    lines[i]=','.join(row)
            f.write_text('\n'.join(lines))
            with patch('app.r6.search',side_effect=AssertionError):
                out=execute(folder,dict(road='C',speed=19.2,comfort=.75,budget=1050),Path(tmp)/'rejected')
            d=json.loads((out/'calibration.json').read_text())
            self.assertTrue(d['issues'])
            self.assertEqual(d['fit'],self.d['fit'])
            self.assertEqual(d['bias'],self.d['bias'])
            self.assertTrue((out/'Twin.html').exists())
            self.assertFalse((out/'result.json').exists())

    def test_input_checks(self):
        with self.assertRaises(ValueError):upload(dict(files={'../vehicle.csv':''}))
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/'input'
            shutil.copytree(DEMO,folder)
            f=folder/'telemetry.csv'
            lines=f.read_text().splitlines()
            for corrupt in [lines[:2]+lines[1:],lines[:1]+[lines[1].replace(',0.0,',',nan,',1)]+lines[2:],
                lines[:4805]+[s.replace('DEMO1','DEMO5') for s in lines[1:1202]]]:
                f.write_text('\n'.join(corrupt))
                with self.assertRaises(ValueError):load_runs(folder,self.car)
            f.write_text('\n'.join(lines))
            p=folder/'runs.csv'
            p.write_text(p.read_text().replace('test','fit'))
            with self.assertRaises(ValueError):load_runs(folder,self.car)

    def test_replay_and_conservative_gate(self):
        path=OUT/'demo'
        result=json.loads((path/'result.json').read_text())
        q=result['twin']
        self.assertAlmostEqual(q['target'],result['request']['comfort']+q['margin'])
        self.assertEqual(result['baseline']['id'],encode(self.car,None,'')['id'])
        self.assertEqual(result['baseline']['id'],encode(VehicleConfig.from_yaml(path/'calibrated.yaml'),None,'')['id'])
        self.assertTrue(result['selected'])
        for r in result['records']:
            np.testing.assert_allclose(r['x'][17:],.5)
            for parts,(lo,hi) in zip(r['parts'],q['pressure']):
                self.assertTrue(lo-1e-8<=parts[6]<=hi+1e-8)
            if r['id'] in result['selected']:
                self.assertTrue(r['ok'] and len(r['runs'])==5)
                self.assertLessEqual(max(r['ride'],r['corrected_wk']),q['target'])
                self.assertLessEqual(max(r['worst']),1e-9)
        for f,h in json.loads((path/'manifest.json').read_text())['files'].items():
            self.assertEqual(digest((path/f).read_bytes()),h)
