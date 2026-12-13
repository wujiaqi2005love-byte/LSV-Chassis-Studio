"""Bounded Phase 6–8 study, independent of the Phase 5 held-out set."""
from pathlib import Path
import argparse, hashlib, json, time, warnings, platform, subprocess
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import yaml
from scipy.stats import qmc
from experiments.optimizers import METHODS,propose
from threadpoolctl import threadpool_limits
from sklearn.exceptions import ConvergenceWarning
from lsvchassis.optim.search import repair,breed,ranking,acquire,engineering
from lsvchassis.accelerated.batch import evaluate_batch
from lsvchassis.dynamics import VehicleConfig
from lsvchassis.metrics import ChassisPerformanceEvaluator
from lsvchassis.doe.design import perturb_config
from lsvchassis.surrogates.models import Emulator

ROOT=Path(__file__).resolve().parents[1]
def digest(b):
    return hashlib.sha256(b).hexdigest()

class Simulator:
    def __init__(self,pid,cfg,path,pool,version):
        self.pid,self.cfg,self.pool=pid,cfg,pool
        self.base=VehicleConfig.from_yaml(ROOT/f'configs/platforms/{pid}.yaml')
        self.ev=ChassisPerformanceEvaluator.for_config(self.base)
        self.cache=path/'cache'/version/pid
        self.cache.mkdir(exist_ok=True,parents=True)

    def call(self,x,high):
        files=[self.cache/(('H' if high else 'L')+digest(u.tobytes())+'.json') for u in x]
        todo=[i for i,p in enumerate(files) if not p.exists()]
        cars=[perturb_config(self.base,x[i]) for i in todo]
        if cars:
            reports=evaluate_batch(cars,self.cfg['road_seed'],'cpp',self.pool) if high else [
                self.ev.evaluate_l1(c) for c in cars]
            for i,r in zip(todo,reports,strict=True):
                payload=dict(x=x[i].tolist(),y=[*r.objectives,*r.constraints],source=r.provenance.value)
                tmp=files[i].with_suffix('.tmp')
                tmp.write_text(json.dumps(payload,allow_nan=False))
                tmp.replace(files[i])
        return np.array([json.loads(p.read_text())['y'] for p in files])

def trial(sim,method,seed):
    c=sim.cfg
    n,b,k=c['initial'],c['batch'],c['levels']
    rng=np.random.default_rng(seed)
    lhs=qmc.LatinHypercube(12,seed=seed).random(n+c['rounds']*b)
    x=engineering(sim.base,sim.ev.profile,k) if method=='A' else repair(lhs[:n],k)
    y=sim.call(x,True)
    steps=[len(y)]
    predictions=[]
    cheap=0
    state=dict(n=n)
    if method not in (*METHODS,'A','B','B_relax','C','D','E','E_mean','E_open','E_warm','E_pure','Random'):
        raise ValueError(method)
    if method=='E_warm':
        # Other platforms contribute normalized design coordinates only.
        warm=[]
        for pid in c['platforms']:
            if pid==sim.pid: continue
            other=Simulator(pid,c,sim.cache.parents[2],sim.pool,sim.cache.parent.name)
            labels=other.call(x,True)
            warm.extend(x[ranking(labels)[:2]])
    if method!='A':
        for i in range(c['rounds']):
            if method in METHODS:
                z=propose(method,x,y,b,k,rng,state)
            elif method=='Random':
                z=repair(lhs[len(x):len(x)+b],k)
            elif method in ('B','B_relax'):
                ids=ranking(y)[:n]
                z=breed(x[ids],y[ids],b,rng,k,method=='B_relax')
            else:
                pure=method in ('C','E_pure')
                active=method.startswith('E')
                model=Emulator('GP' if pure else 'AR1GP' if active else 'ResidualGP',seed)
                low=np.zeros_like(y) if pure else sim.call(x,False)
                cheap+=0 if pure else (n if i==0 else b)
                model.fit(x,low,y)
                if active:
                    candidates=repair(qmc.LatinHypercube(12,seed=seed+100+i).random(c['pool']),k)
                else:
                    candidates=breed(x,y,c['pool'],rng,k)
                if method=='E_warm':
                    neighbors=repair(np.array(warm)+rng.normal(0,.075,(len(warm),12)),k)
                    candidates[:len(warm)]=neighbors
                inputs=np.zeros((len(candidates),15)) if pure else sim.call(candidates,False)
                cheap+=0 if pure else len(candidates)
                mean,std=model.predict(candidates,inputs)
                if active:
                    ids=acquire(candidates,x,y,mean,std*(method!='E_mean'),b,rng,method!='E_open')
                else:
                    ids=ranking(mean)[:b]
                z=candidates[ids]
                predictions.extend(mean[ids].tolist())
            x=np.vstack([x,z])
            y=np.vstack([y,sim.call(z,True)])
            steps.append(len(y))
    return dict(platform=sim.pid,method=method,seed=seed,x=x.tolist(),y=y.tolist(),
                source_l2=(len(c["platforms"])-1)*n if method=="E_warm" else 0,steps=steps,predictions=predictions,l1=cheap)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default='configs/study.yaml')
    parser.add_argument('--out',default='results/study')
    a=parser.parse_args()
    config=Path(a.config).read_bytes()
    c=yaml.safe_load(config)
    out=Path(a.out)
    out.mkdir(exist_ok=True,parents=True)
    files=sorted([*ROOT.glob('src/**/*.py'),*ROOT.glob('src/**/*.cu'),*ROOT.glob('configs/platforms/*.yaml')])
    version=digest(b''.join(f.read_bytes() for f in files)+str(c['road_seed']).encode())
    if not (2<=c['batch']<=c['initial']<=c['pool'] and c['rounds']>=1):
        raise ValueError('Require 2 <= batch <= initial <= pool')
    trials=[]
    with threadpool_limits(1), ProcessPoolExecutor(c['workers']) as pool:
        for pid in c['platforms']:
            sim=Simulator(pid,c,out,pool,version)
            for seed in c['seeds']:
                for method in c['methods']:
                    start=time.monotonic()
                    with warnings.catch_warnings(record=True) as w:
                        warnings.simplefilter('always',ConvergenceWarning)
                        r=trial(sim,method,seed)
                    r.update(seconds=time.monotonic()-start,warnings=len(w))
                    trials.append(r)
                    print(pid,seed,method,round(r['seconds'],2),flush=True)
                    tmp=out/'trials.tmp'
                    tmp.write_text(json.dumps(trials,allow_nan=False))
                    tmp.replace(out/'trials.json')
    from experiments.report import build
    build(c,out,trials,version,digest(config))

if __name__=='__main__':
    main()
