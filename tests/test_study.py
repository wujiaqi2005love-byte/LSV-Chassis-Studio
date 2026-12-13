import unittest
import numpy as np
import pandas as pd
from lsvchassis.optim.search import repair,ranking,front,acquire,breed
from experiments.optimizers import propose,METHODS,CMA
from experiments.report import stats

class Study(unittest.TestCase):
    def test_constraints_first(self):
        y=np.zeros((4,15))
        y[:,:2]=[[0,0],[1,2],[2,1],[3,3]]
        y[0,7]=.01
        self.assertEqual(front(y).tolist(),[1,2])
        self.assertEqual(ranking(y)[-1],0)
        y[:,8]=1
        self.assertEqual(len(front(y)),0)
    def test_mixed(self):
        x=repair(np.linspace(-1,2,144).reshape(12,12),7)
        np.testing.assert_allclose(x,repair(x,7))
        self.assertTrue(((x>=0)&(x<=1)).all())
        self.assertRaises(ValueError,repair,x,1)
    def test_zdt1(self):
        rng=np.random.default_rng(33)
        x=repair(rng.random((12,12)),7)
        def zdt1(x):
            g=1+9*x[:,1:].mean(1)
            return np.c_[x[:,0],g*(1-np.sqrt(x[:,0]/g)),np.zeros((len(x),13))]
        y=zdt1(x)
        for method in METHODS:
            state={'n':12}
            a=propose(method,x,y,4,7,rng,state)
            b=propose(method,np.vstack([x,a]),np.vstack([y,zdt1(a)]),4,7,rng,state)
            self.assertEqual(b.shape,(4,12))
            np.testing.assert_allclose(b,repair(b,7))
        for _ in range(15):
            x=np.vstack([x,breed(x,zdt1(x),8,rng,7)])
            x=x[ranking(zdt1(x))[:12]]
        self.assertLess(zdt1(x)[:,1].min(),y[:,1].min())
    def test_cma_rosenbrock(self):
        rng=np.random.default_rng(3)
        c=CMA(np.array([-1.,1.]),10)
        for i in range(120):
            x=c.ask(rng,10)
            f=(1-x[:,0])**2+100*(x[:,1]-x[:,0]**2)**2
            c.tell(x,np.argsort(f))
        self.assertLess(f.min(),1e-4)
    def test_acquisition(self):
        rng=np.random.default_rng(6)
        x=rng.random((16,12))
        y=np.ones((4,15))
        ids=acquire(x,x[:4],y,np.ones((16,15)),np.zeros((16,15)),4,rng)
        self.assertEqual(len(set(ids)),4)
    def test_statistics(self):
        df=pd.DataFrame([dict(platform='p',method=m,seed=i,hv=i+v)
            for i in range(10) for m,v in [('B',0),('D',1),('E',0)]])
        self.assertEqual(stats(df.iloc[:9]),[])
        tests=stats(df)
        self.assertEqual(tests[0]['rank_biserial'],1.)
        self.assertEqual(tests[1]['holm'],1.)
