"""Re-fit three GP variants using complete cached training prefixes only."""
import sys,os,json,warnings,argparse
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.exceptions import ConvergenceWarning
from lsvchassis.surrogates.models import Emulator,classification,calibrate
from lsvchassis.doe.design import FACTORS
ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'results/repeat'

def snapshot(count):
    os.environ['LSV_BACKEND']='cpp'
    sys.path.insert(0,str(ROOT/'scripts'))
    import phase5_data as d
    if d.BACKEND!='cpp' or not 1<=count<=10: raise ValueError('Invalid cache or seed count')
    d.CFG['repeat']=dict(sizes=[100],seeds=list(range(5101,5101+count)),test=200)
    rows,jobs=d.plan('repeat')
    entries=[]
    for row in rows:
        key=row['key']
        pid,_,x,version,road=jobs[key]
        item=json.loads((d.OUT/'cache'/f'{key}.json').read_text())
        if (item['platform'],item['x'],item['version'],item['seed'],item['targets'])!=(pid,x.tolist(),version,road,d.TARGETS):
            raise ValueError('Stale record '+key)
        entries.append(dict(**row,version=version,road=road,**dict(zip(FACTORS,x)),
                            **{tag+t:v for tag in ('SIM-L1','SIM-L2') for t,v in zip(d.TARGETS,item[tag],strict=True)}))
    pd.DataFrame(entries).to_parquet(out/'snapshot.parquet',index=False)

def matrices(df):
    a=[df[list(FACTORS)].to_numpy(),df.filter(regex='^SIM-L1').to_numpy(),df.filter(regex='^SIM-L2').to_numpy()]
    if not all(np.isfinite(v).all() for v in a):raise ValueError('Bad data')
    return a

def run():
    df=pd.read_parquet(out/'snapshot.parquet')
    records=[]
    for pid,group in df.groupby('platform'):
        u,ltest,truth=matrices(group[group.split=='test'])
        for seed,train in group[group.split=='train'].groupby('seed'):
            if len(train)!=100 or len(u)!=200:raise ValueError('Incomplete split')
            x,low,y=matrices(train)
            for name in ['GP','ResidualGP','AR1GP']:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always',ConvergenceWarning)
                    sigma=calibrate(name,int(seed),x,low,y)
                    pred=Emulator(name,int(seed)).fit(x,low,y).predict(u,ltest)[0]
                err=pred[:,0]-truth[:,0]
                for margin in (0.,1.):
                    check=pred.copy()
                    # Deterministic residuals with zero observed error must stay unchanged.
                    active=sigma[6:]>1.01e-8*np.maximum(1,abs(y[:,6:]).mean(0))
                    check[:,6:]+=margin*sigma[6:]*active
                    records.append(dict(platform=pid,seed=seed,method=name,margin=margin,
                        ride_rmse=np.mean(err**2)**.5,coverage=np.mean(abs(err)<=1.644853627*sigma[0]),
                        warnings=len(caught),**classification(truth,check)))
            print(pid,seed,flush=True)
    table=pd.DataFrame(records)
    table.to_csv(out/'metrics.csv',index=False)
    summary=table.groupby(['method','margin','seed'])[['test','feasible','predicted','false_pass','false_reject']].sum()
    summary[['ride_rmse','coverage']]=table.groupby(['method','margin','seed'])[['ride_rmse','coverage']].mean()
    summary.to_csv(out/'by_seed.csv')
    print(summary.groupby(level=[0,1]).median())

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--snapshot',type=int)
    parser.add_argument('--out',type=Path,default=out)
    args=parser.parse_args()
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    if args.snapshot: snapshot(args.snapshot)
    with threadpool_limits(1):run()
