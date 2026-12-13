"""Common-box HV, empirical union reference, paired statistics and offline UI."""
from pathlib import Path
import hashlib, json, platform, subprocess, sys
from importlib.metadata import version
import numpy as np
import pandas as pd
import yaml
from scipy.stats import qmc,wilcoxon,rankdata
from lsvchassis.optim.search import front,violation
from lsvchassis.metrics.pareto import igd_plus
from lsvchassis.metrics.scenarios import SCENARIO_PROFILES
from lsvchassis.dynamics import VehicleConfig
from lsvchassis.doe.design import perturb_config,FACTORS
from lsvchassis.metrics import OBJECTIVE_NAMES,CONSTRAINT_NAMES
ROOT=Path(__file__).resolve().parents[1]

def settings(car):
    f,r=car.front_suspension,car.rear_suspension
    return [[a.spring.k_linear/1000,a.damper.c_comp_ls,a.damper.c_reb_ls,a.anti_roll_bar_k,
             t*1000,a.spring.jounce_travel*1000,w.inflation_pressure_bar,
             a.spring.preload_deflection*1000,w.unloaded_radius*2000] for a,t,w in
            [(f,car.track_front,car.front_tire),(r,car.track_rear,car.rear_tire)]]

def stats(df):
    pairs=[]
    for pid,g in df.groupby('platform'):
        table=g.pivot(index='seed',columns='method',values='hv')
        if 'B' not in table: continue
        for method in table:
            if method in ('A','B'): continue
            diff=(table[method]-table.B).dropna().to_numpy()
            if len(diff)<10: continue
            nonzero=diff[diff!=0]
            p=wilcoxon(diff).pvalue if len(nonzero) else 1.
            ranks=rankdata(abs(nonzero))
            effect=(ranks@np.sign(nonzero))/ranks.sum() if len(nonzero) else 0.
            pairs.append(dict(platform=pid,method=method,n=len(diff),p=float(p),rank_biserial=float(effect)))
    adj=0.
    for i,row in enumerate(sorted(pairs,key=lambda r:r['p'])):
        adj=max(adj,min(1.,(len(pairs)-i)*row['p']))
        row['holm']=adj
    return pairs

def build(c,out,trials,source,config):
    records,rows,ui=[],[],{}
    for pid in c['platforms']:
        base=VehicleConfig.from_yaml(ROOT/f'configs/platforms/{pid}.yaml')
        profile=SCENARIO_PROFILES[pid]
        runs=[r for r in trials if r['platform']==pid]
        designs={}
        for run in runs:
            for i,(x,y) in enumerate(zip(run['x'],run['y'],strict=True)):
                key=hashlib.sha256(np.array(x).tobytes()).hexdigest()[:12]
                car=perturb_config(base,x)
                item=designs.setdefault(key,dict(id=key,x=x,y=y,parts=settings(car),
                    bias=car.brake_bias_front,methods=[]))
                if item['y']!=y: raise ValueError('Inconsistent L2 for same design')
                if run['method'] not in item['methods']: item['methods'].append(run['method'])
                records.append(dict(platform=pid,method=run['method'],seed=run['seed'],order=i+1,
                    design=key,**dict(zip(FACTORS,x)),**dict(zip((*OBJECTIVE_NAMES,*CONSTRAINT_NAMES),y))))
        points=list(designs.values())
        Y=np.array([p['y'] for p in points])
        if not np.isfinite(Y).all(): raise ValueError('Nonfinite simulation')
        idx=front(Y)
        for i in idx: points[i]['front']=True
        lo=Y[:,:6].min(0)
        span=np.maximum(np.ptp(Y[:,:6],axis=0),1e-9)
        ref=(Y[idx,:6]-lo)/span
        probes=qmc.Sobol(6,seed=7301).random_base2(c['hv_power'])*1.1
        def hv(f):
            mask=np.zeros(len(probes),bool)
            for v in f: mask|=(probes>=v).all(1)
            return float(mask.mean()*1.1**6)
        target=hv(ref)
        table=[]
        for run in runs:
            y=np.array(run['y'])
            curve=[]
            for count in run['steps']:
                f=(y[front(y[:count]),:6]-lo)/span
                curve.append(hv(f))
            predictions=np.array(run['predictions'])
            row=dict(platform=pid,method=run['method'],seed=run['seed'],source_l2=run["source_l2"],l2=len(y),l1=run['l1'],
                feasible=int((violation(y)==0).sum()),nd=len(f),hv=curve[-1],
                igd=float(igd_plus(f,ref)) if len(f) else None,
                at95=next((t for t,v in zip(run['steps'],curve) if target and v>=.95*target),None),
                seconds=run['seconds'],warnings=run['warnings'])
            if len(predictions):
                actual=y[-len(predictions):]
                row['false_pass']=int(((violation(predictions)==0)&(violation(actual)>0)).sum())
                row['ride_rmse']=float(np.mean((actual[:,0]-predictions[:,0])**2)**.5)
            table.append(dict(**row,curve=curve,steps=run['steps']))
            rows.append(row)
        ui[pid]=dict(points=points,table=table,weights=profile.compromise_weights,
            road=profile.road_class,loads=profile.load_fractions,base=settings(base),
            tires=[base.front_tire.name,base.rear_tire.name],refHV=target,lower=lo.tolist(),
            upper=(lo+1.1*span).tolist(),mass=base.curb_mass,payload=base.max_payload_mass)
        print(pid,len(Y),'unique',len(idx),'front',flush=True)
    pd.DataFrame(records).to_parquet(out/'evaluations.parquet',index=False)
    df=pd.DataFrame(rows)
    df.to_csv(out/'comparison.csv',index=False)
    df.groupby(['platform','method']).hv.quantile([.25,.5,.75]).unstack().to_csv(out/'quartiles.csv')
    (out/'tests.json').write_text(json.dumps(stats(df),indent=2))
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    manifest=dict(schema=1,config=c,source=source,config_hash=config,git=subprocess.run(
        ['git','rev-parse','--verify','HEAD'],capture_output=True,text=True).stdout.strip() or None,
        scripts={p.name:sha(p) for p in [ROOT/'experiments/run.py',ROOT/'experiments/optimizers.py',Path(__file__),ROOT/'app/template.html']},
        python=sys.version,host=platform.platform(),versions={k:version(k) for k in
        ['numpy','scipy','scikit-learn','pandas','pyarrow']},provenance=['SIM-L1','SIM-L2'],
        assumed=True,trials=sha(out/'trials.json'))
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    data=json.dumps(dict(config=c,platforms=ui,source=source),allow_nan=False).replace('<','\\u003c')
    page=(ROOT/'app/template.html').read_text().replace('__DATA__',data)
    (out/'Chassis.html').write_text(page)

if __name__=='__main__':
    out=ROOT/'results/study'
    m=json.loads((out/'manifest.json').read_text())
    p=out/'trials.json'
    if hashlib.sha256(p.read_bytes()).hexdigest()!=m['trials']: raise ValueError('Trial snapshot changed')
    build(m['config'],out,json.loads(p.read_text()),m['source'],m['config_hash'])
