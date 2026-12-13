"""Local, rebuildable case index and simulation-only Bayesian design policy."""
import json, re
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from sklearn.ensemble import ExtraTreesRegressor
from app.inverse import ROOT,PRESETS,VehicleConfig,parse,digest,score,features,diverse,DIM,SEEDS

def read(path):
    return json.loads(path.read_text())

def checked(folder,names):
    manifest=read(folder/'manifest.json')
    for name in names:
        if digest((folder/name).read_bytes())!=manifest['files'][name]:
            raise ValueError('校验失败 '+name)
    return manifest

def index(root=ROOT/'results',demo=False):
    """Do not import model predictions as measurements. Never load a serialized estimator."""
    cases={}
    skipped=[]
    dirs=[root/'inverse'/pid for pid in PRESETS]
    dirs+= [root/'twin'/'demo'] if demo else sorted((root/'twin').glob('*'))
    for folder in dirs:
        if not folder.is_dir():continue
        twin=folder.parent.name=='twin'
        try:
            names=['result.json']
            if twin:names+=['calibration.json','calibrated.yaml']
            manifest=checked(folder,names)
            data=read(folder/'result.json')
            q,car,_=parse(data['request'])
            cal=None
            key='SIM-'+q['platform']
            source='SIM'
            if twin:
                cal=read(folder/'calibration.json')
                source=cal['vehicle']['source']
                if source not in ('DEMO','USER_INPUT') or cal['issues'] or not cal['fit']['converged']:
                    raise ValueError('标定未通过')
                if cal['inputs']!=manifest['inputs'] or not any(r['split']=='test' for r in cal['runs']):
                    raise ValueError('缺少验证或输入不一致')
                car=VehicleConfig.from_yaml(folder/'calibrated.yaml')
                key=cal['inputs']['telemetry.csv']
                q=cal['request']
                if not re.fullmatch('[0-9a-f]{64}',key) or car.platform_id!=q['platform']:
                    raise ValueError('车型或遥测哈希不一致')
                if key in cases:
                    skipped.append([folder.name,'遥测重复'])
                    continue
            if any(r['runs'][0]['seed']!=SEEDS[0] or len(r['x'])!=DIM for r in data['records']):
                raise ValueError('设计数据不兼容')
            cases[key]=dict(key=key,source=source,q=q,car=car,cal=cal,data=data,folder=folder,
                            sha=manifest['files']['result.json'])
        except (ValueError,KeyError,TypeError,IndexError,OSError,AttributeError) as e:
            skipped.append([folder.name,str(e)])
    return cases,skipped

def vector(car,q):
    return np.array([q['mass'],q['payload']+50,car.wheelbase,car.track_front,car.track_rear,
                     car.cg_h_curb,q['speed'],2**'BCDE'.index(q['road'])],float)

def neighbors(cases,car,q,source):
    target=vector(car,q)
    rows=[]
    for key,c in cases.items():
        if (c['source']=='DEMO') != (source=='DEMO') and c['source']!='SIM':continue
        v=vector(c['car'],c['q'])
        distance=float(np.sqrt(np.mean(np.log(v/target)**2)))
        rows.append(dict(key=key,source=c['source'],distance=distance,platform=c['q']['platform'],
            mass=c['q']['mass'],payload=c['q']['payload'],speed=c['q']['speed'],road=c['q']['road'],
            count=len(c['data']['records']),sha=c['sha'],vehicle=c['cal']['vehicle']['record_id'] if c['cal'] else '基型'))
    return sorted(rows,key=lambda r:(r['distance'],r['key']))

def relative(c):
    """Normalize by own first-road baseline. No other seeds or pass flags enter training."""
    data=c['data']
    base=max(data['baseline']['runs'][0]['wk'])
    rows=data['records']
    return np.array([r['x'] for r in rows]),np.array([max(r['runs'][0]['wk'])/base for r in rows])

def forest(X,y):
    return ExtraTreesRegressor(n_estimators=80,random_state=721,min_samples_leaf=2,n_jobs=1).fit(X,y)

def train(cases,near):
    # Score cross-platform transfer on the fixed four-platform benchmark.
    sims={r['platform']:relative(cases[r['key']]) for r in near if r['source']=='SIM'}
    if len(sims)!=4:raise ValueError('四个平台的 R5 基准不完整或校验失败')
    cv={}
    for pid,(X,y) in sims.items():
        tx,ty=map(np.concatenate,zip(*(v for k,v in sims.items() if k!=pid)))
        pred=forest(tx,ty).predict(X)
        cv[pid]=dict(mae=float(np.mean(abs(pred-y))),constant=float(np.mean(abs(ty.mean()-y))),n=len(y))
    pairs=[relative(cases[r['key']]) for r in near]
    X,y=map(np.concatenate,zip(*pairs))
    return forest(X,y),cv,len(y)

def condition_plan(q,cal,maximum,history=()):
    # Fit a residual field on the target vehicle only. Test responses stay sealed.
    runs=cal['runs'] if cal else []
    fit=[r for r in runs if r['split']=='fit']
    cap=min(maximum,q['speed'])
    grid=np.unique(np.round(np.linspace(3.6 if cap<6 else .6*cap,cap,6),5))
    points=np.array([(v,l) for v in grid for l in np.linspace(0,1,5)])
    scales=np.array([max(.2*cap,1),.35])
    X=np.array([[r['kmh'],r['load']] for r in fit]).reshape(-1,2)
    y=np.array([r['wk'][0]-r['wk'][2] for r in fit])
    # Similar R6 vehicles supply only a weak prior, never their validation labels.
    offsets=np.zeros(len(X))
    prior=np.zeros(len(points))
    if history:
        hx=np.array([[r['kmh'],r['load'],distance] for r,distance in history])
        hy=np.array([r['wk'][0]-r['wk'][2] for r,_ in history])
        reg=GaussianProcessRegressor(kernel=Matern([*scales,.25],nu=1.5),alpha=.12,optimizer=None).fit(hx,hy)
        prior=reg.predict(np.c_[points,np.zeros(len(points))])
        if len(X):offsets=reg.predict(np.c_[X,np.zeros(len(X))])
    def cov(a,b):
        return np.exp(-.5*np.sum(((a[:,None]-b)/scales)**2,axis=2))
    K=cov(points,points)
    mean=prior.copy()
    if len(X):
        weights=np.linalg.solve(cov(X,X)+.05*np.eye(len(X)),cov(X,points))
        K-=cov(points,X)@weights
        mean+=weights.T@(y-offsets)
    blocked={(round(r['kmh'],5),round(r['load'],5)) for r in runs}
    plan=[]
    for _ in range(3):
        gain=(K*K).sum(0)/(K.diagonal()+.05)
        ids=[i for i,(v,l) in enumerate(points) if (v,l) not in blocked]
        if not ids:break
        j=max(ids,key=lambda i:gain[i])
        v,l=points[j]
        blocked.add((v,l))
        plan.append(dict(speed=float(v),load=float(l),payload=float(l*q['payload']),
                     reduction=float(gain[j]/np.trace(K)),bias=float(mean[j]) if fit or history else None))
        K-=np.outer(K[:,j],K[j,:])/(K[j,j]+.05)
    return plan

class Policy:
    def __init__(self,cases,near,model,car,pressure):
        self.cases,self.near,self.model=cases,near,model
        self.car,self.pressure=car,pressure
        self.log=[]

    def project(self,X):
        x=np.clip(np.array(X,float),0,1)
        x[:,17:]=np.rint(x[:,17:]*2)/2
        if self.pressure:
            x[:,17:]=.5
            for j,tire in enumerate([self.car.front_tire,self.car.rear_tire]):
                lo,hi=(np.array(self.pressure[j])/tire.inflation_pressure_bar-.75)/.60
                x[:,8+j]=np.clip(x[:,8+j],max(0.,lo),min(1.,hi))
        return x

    def starts(self):
        seeds=[]
        for r in self.near:
            data=self.cases[r['key']]['data']
            best=[x for x in data['records'] if x['ok']]
            if not best:continue
            for j in diverse([features(x) for x in best],data['request'],4):
                x=self.project([best[j]['x']])[0].tolist()
                if x not in seeds:seeds.append(x)
                if len(seeds)>=8:return seeds
        return seeds

    def propose(self,records,req,rng):
        X=np.array([r['x'] for r in records])
        y=np.array([features(r) for r in records])
        leaders=X[diverse(y,req,5)]
        pool=self.project(np.vstack([leaders[rng.integers(5,size=512)]+rng.normal(0,.09,(512,DIM)),
                                     rng.random((256,DIM))]))
        # Four expected-improvement objectives share the same GP covariance.
        z=np.log1p(score(y,req))
        gp=GaussianProcessRegressor(kernel=Matern(1.,nu=2.5),alpha=.0025,normalize_y=True,optimizer=None).fit(X,z)
        mu,sd=gp.predict(pool,return_std=True)
        sd=np.maximum(sd,1e-9)
        delta=z.min(0)-mu
        u=delta/sd
        ei=delta*ndtr(u)+sd*np.exp(-.5*u*u)/np.sqrt(2*np.pi)
        prior=self.model.predict(pool)
        weight=np.exp(-np.clip((prior-np.median(prior))*4,-.5,.5))
        dist=np.linalg.norm(pool[:,None]-X,axis=2).min(1)
        chosen=[]
        for k in (3,0,1,2):
            merit=ei[:,k]*weight*np.minimum(dist/.35,1.)
            merit[dist<1e-6]=-np.inf
            j=int(merit.argmax())
            chosen.append(j)
            self.log.append(dict(round=len(self.log)//4+1,objective=k,ei=float(ei[j,k]),
                score_sd=float(sd[j,k]),wk_ratio=float(prior[j])))
            dist=np.minimum(dist,np.linalg.norm(pool-pool[j],axis=1))
        return pool[chosen].tolist()
