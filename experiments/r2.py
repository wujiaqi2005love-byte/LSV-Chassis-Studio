"""Join only matching frozen road audits to the offline workbench."""
import json
import numpy as np
import pandas as pd
from experiments.roads import frozen,study,out,sha
from experiments.report import ROOT
from lsvchassis.metrics import OBJECTIVE_NAMES,CONSTRAINT_NAMES

def build():
    m,_=frozen()
    audit=json.loads((out/'manifest.json').read_text())
    if audit['trials']!=m['trials'] or audit['source']!=m['source'] or sha((out/'roads.csv').read_bytes())!=audit['hash']:
        raise ValueError('Road audit does not match frozen snapshot')
    base=(study/'Chassis.html').read_text()
    data=json.JSONDecoder().raw_decode(base.split('const db=',1)[1])[0]
    if data['source']!=m['source']:raise ValueError('Stale page')
    roads=pd.read_csv(out/'roads.csv',dtype={'design':str})
    summary=[]
    for pid,d in data['platforms'].items():
        for p in d['points']:
            if not p.get('front'):continue
            sub=roads[(roads.platform==pid)&(roads.design==p['id'])]
            if list(sub.road)!=[audit['baseline'],*audit['seeds']]:raise ValueError(p['id'])
            y=sub[[*OBJECTIVE_NAMES,*CONSTRAINT_NAMES]].to_numpy()
            if not np.isfinite(y).all() or not np.allclose(y[0],p['y'],atol=1e-10,rtol=1e-10):raise ValueError(p['id'])
            p['roads']=[dict(seed=int(seed),ride=v[0],load=v[2],g=list(v[6:])) for seed,v in zip(sub.road,y)]
            p['allPass']=bool((y[:,6:]<=1e-9).all())
            summary.append(dict(platform=pid,design=p['id'],passed=p['allPass'],
                ride_min=y[:,0].min(),ride_max=y[:,0].max(),worst_c8=y[:,13].max(),cost=y[0,5]))
    df=pd.DataFrame(summary)
    if len(df)*5!=len(roads):raise ValueError('Unexpected audit rows')
    df.to_csv(out/'summary.csv',index=False)
    data['audit']=audit
    follow=out/'followup.csv'
    if follow.exists():
        case=pd.read_csv(follow)
        check=case[case.group=='holdout']
        if len(check):
            series=[]
            for name,g in check.groupby('change',sort=False):
                if list(g.road)!=list(range(911,921)):raise ValueError('Incomplete holdout')
                series.append(dict(name=name,count=int((g[list(CONSTRAINT_NAMES)]<=1e-9).all(axis=1).sum()),
                    ride=g[OBJECTIVE_NAMES[0]].mean(),cost=g[OBJECTIVE_NAMES[5]].mean(),
                    c8=g[CONSTRAINT_NAMES[7]].max(),values=g[[OBJECTIVE_NAMES[0],CONSTRAINT_NAMES[7]]].values.tolist()))
            if len(series)!=2 or series[0]['name']!='original':raise ValueError('Not a paired experiment')
            data['followup']=series
    page=(ROOT/'app/template.html').read_text().replace('__DATA__',json.dumps(data,allow_nan=False).replace('<','\\u003c'))
    (study/'Chassis-R2.html').write_text(page)
    print(df.groupby('platform').passed.agg(['size','sum']))

if __name__=='__main__':build()
