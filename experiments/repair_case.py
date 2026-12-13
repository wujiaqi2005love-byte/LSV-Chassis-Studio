"""Small one-factor follow-up. Do not reuse the screening roads as confirmation."""
import json
import numpy as np
import pandas as pd
from experiments.roads import out,frozen,sha,seeds
from lsvchassis.metrics import OBJECTIVE_NAMES,CONSTRAINT_NAMES
from lsvchassis.dynamics import VehicleConfig
from lsvchassis.doe.design import perturb_config,FACTORS
from lsvchassis.accelerated.batch import evaluate_batch
from experiments.report import ROOT

def run():
    m,runs=frozen()
    pid='offroad_single'
    base=VehicleConfig.from_yaml(ROOT/f'configs/platforms/{pid}.yaml')
    center=next(np.array(x) for r in runs if r['platform']==pid for x in r['x']
                if sha(np.array(x).tobytes())[:12]=='b8d09677bff3')
    candidates={'original':center}
    for i in range(4):
        for sign in [-1,1]:
            u=center.copy()
            u[i]+=sign/(m['config']['levels']-1)
            if -1e-10<=u[i]<=1+1e-10:
                candidates[FACTORS[i]+str(sign)]=np.clip(u,0,1)
    for step in (0,1,2,3,4):
        for pressure in (0,-.15,-.3):
            if step<2 and pressure==0:continue
            u=center.copy()
            u[2]+=step/(m['config']['levels']-1)
            u[8]+=pressure
            candidates[f'front_{step}_dp{pressure}']=u
    def scan(items,group,roads):
        records=[]
        for seed in roads:
            batch=evaluate_batch([perturb_config(base,x) for x in items.values()],seed,'cpp')
            for (name,x),r in zip(items.items(),batch,strict=True):
                records.append(dict(group=group,road=seed,change=name,passed=max(r.constraints)<=1e-9,
                    **dict(zip(FACTORS,x)),**dict(zip((*OBJECTIVE_NAMES,*CONSTRAINT_NAMES),[*r.objectives,*r.constraints]))))
        return pd.DataFrame(records)
    trial=scan(candidates,'screen',[42,*seeds])
    feasible=trial.groupby('change').passed.all()
    options=trial[trial.change.isin(feasible[feasible].index)]
    if not options.empty:
        name=options.groupby('change')[CONSTRAINT_NAMES[7]].max().idxmin()
        check=scan({'original':center,name:candidates[name]},'holdout',list(range(911,921)))
        trial=pd.concat([trial,check])
    trial.to_csv(out/'followup.csv',index=False)
    print(trial.groupby(['group','change']).agg({'passed':'sum',CONSTRAINT_NAMES[7]:'max',OBJECTIVE_NAMES[0]:'mean'}).to_string())

if __name__=='__main__':run()
