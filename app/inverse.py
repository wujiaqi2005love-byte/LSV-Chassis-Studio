"""R5 constrained inverse search. Final decisions use new nonlinear simulations."""
import json,hashlib,math,os
from pathlib import Path
from dataclasses import replace,asdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import qmc
from sklearn.ensemble import ExtraTreesRegressor
from lsvchassis.dynamics import VehicleConfig
from lsvchassis.metrics import ChassisPerformanceEvaluator,CONSTRAINT_NAMES
from lsvchassis.metrics.scenarios import SCENARIO_PROFILES
from lsvchassis.metrics.pareto import is_pareto_efficient
from lsvchassis.accelerated.batch import simulate,reference_turn
from lsvchassis.doe.design import perturb_config,FACTORS
from lsvchassis.data.provenance import Provenance
from experiments.report import ROOT,settings

PRESETS=json.loads((ROOT/'configs/inverse.json').read_text())
TITLES=dict(golf_cart='高尔夫球车',sightseeing='景区观光车',beach_buggy='沙滩车',offroad_single='单人越野车')
SEEDS=[42,1501,1502,1503,1504]
FEATURES=[*FACTORS,'track_rear','rebound_f','rebound_r','knee_f','knee_r','diameter','width_f','width_r']
DIM=len(FEATURES)
LIMIT=1e-9
def digest(b):return hashlib.sha256(b).hexdigest()

def parse(req):
    if not isinstance(req,dict) or set(req)!=set(PRESETS['golf_cart']):raise ValueError('请提供车型及完整六项需求')
    pid=req['platform']
    if pid not in TITLES or req['road'] not in ['B','C','D','E']:raise ValueError('未知车型或路面等级')
    req=req.copy()
    for k in ['mass','payload','speed','comfort','budget']:
        if type(req[k]) not in (float,int) or not math.isfinite(req[k]) or req[k]<0 or (k!='payload' and req[k]==0):
            raise ValueError(k+' 输入无效')
        req[k]=float(req[k])
    car=VehicleConfig.from_yaml(ROOT/f'configs/platforms/{pid}.yaml')
    if not 3.6<=req['speed']<=car.max_speed_kmh:raise ValueError(f"巡航速度应在 3.6 至 {car.max_speed_kmh} km/h 内")
    unsprung=2*(car.front_suspension.unsprung_mass_corner+car.rear_suspension.unsprung_mass_corner)
    ratio=(req['mass']-unsprung)/(car.curb_mass-unsprung)
    if ratio<=0:raise ValueError('整备质量必须高于簧下质量')
    car.curb_mass=req['mass']
    car.max_payload_mass=req['payload']
    car.nominal_payload_mass=min(req['payload'],car.nominal_payload_mass)
    car.ixx_curb*=ratio
    car.iyy_curb*=ratio
    car.izz_curb*=req['mass']/PRESETS[pid]['mass']
    for load in [0,1]:
        props=car.with_load_fraction(load)
        if min(props['a'],props['b'],props['h_sprung'])<=0:raise ValueError('该质量和载荷与基型重心不相容')
    prof=replace(SCENARIO_PROFILES[pid],road_class=req['road'],cruise_speed_fraction=req['speed']/car.max_speed_kmh)
    return req,car,prof

def design(base,x):
    x=np.asarray(x,float)
    if x.shape!=(DIM,) or not np.all((x>=0)&(x<=1)):raise ValueError('搜索变量越界')
    c=perturb_config(base,x[:12])
    rear=.95+.20*x[12]
    c.track_rear=base.track_rear*rear
    c.rear_suspension.spring_track=c.track_rear if c.rear_suspension.topology=='independent' else base.rear_suspension.spring_track*rear
    # Three notional diameter families, with separately sized front/rear widths.
    scale=.96+.04*round(2*x[17])
    dz=(scale-1)*(base.front_tire.unloaded_radius+base.rear_tire.unloaded_radius)/2
    c.ground_clearance_curb+=dz
    c.cg_h_curb+=dz
    c.payload_cg_z+=dz
    for i,(ax,tire) in enumerate([(c.front_suspension,c.front_tire),(c.rear_suspension,c.rear_tire)]):
        d=ax.damper
        d.c_reb_ls*=.8+.4*x[13+i]
        d.v_knee_comp*=.75+.50*x[15+i]
        d.v_knee_reb*=.75+.50*x[15+i]
        w=.92+.08*round(2*x[18+i])
        tire.name=f'SIM-{2*tire.unloaded_radius*scale*1000:.1f}x{tire.width*w*1000:.1f}'
        tire.width*=w
        tire.unloaded_radius*=scale
        tire.wheel_inertia*=scale**2
        tire.k_carcass*=w
        tire.k_pressure_coeff*=w
    return c

def batch(cars,profile,seed,pool=None):
    # Use an explicit profile without mutating the shared R1–R4 configuration.
    ev=ChassisPerformanceEvaluator(profile)
    loads=profile.load_fractions
    gs=[ev.l2_stages(c,f,seed) for c in cars for f in loads]
    requests=[next(g) for g in gs]
    done=[]
    for i in range(3):
        if i==2 and profile.platform_id=='sightseeing':
            jobs=[(m.cfg,m.load_fraction,m.controls.target_speed_mps,math.radians(profile.jturn_steer_deg),end,dt)
                  for m,end,dt,_ in requests]
            responses=(pool.map if pool else map)(reference_turn,jobs)
        else:responses=simulate(requests,'cpp')
        following=[]
        for g,r in zip(gs,responses,strict=True):
            try:following.append(g.send(r))
            except StopIteration as result:done.append(result.value)
        requests=following
    if len(done)!=len(gs):raise RuntimeError('不完整的载荷结果')
    n=len(loads)
    return [ev._aggregate_report(c,'L2',Provenance.SIM_L2,dict(zip(loads,done[j*n:(j+1)*n]))) for j,c in enumerate(cars)]

def raw(report,seed):
    wk=[m.vibration.iso2631_wk_seat_rms_mps2 for m in report.per_load.values()]
    vals=[*report.objectives,*report.constraints,*wk,report.summary_metrics['obstacle_peak_seat_acc_mps2']]
    if not np.isfinite(vals).all():raise ValueError('出现非有限仿真结果，请检查车型输入')
    return dict(seed=seed,objectives=report.objectives.tolist(),constraints=report.constraints.tolist(),wk=wk,peak=vals[-1])

def summarize(r,req):
    runs=r['runs']
    r['worst']=np.max([z['constraints'] for z in runs],axis=0).tolist()
    r['ride']=max(max(z['wk']) for z in runs)
    r['peak']=max(z['peak'] for z in runs)
    r['cost']=runs[0]['objectives'][5]
    r['load']=max(z['objectives'][2] for z in runs)
    r['mean']=float(np.mean([z['wk'] for z in runs]))
    r['fail']=['C'+str(i+1) for i,g in enumerate(r['worst']) if g>LIMIT]
    if r['ride']>req['comfort']:r['fail'].append('舒适性')
    if r['cost']>req['budget']:r['fail'].append('预算')
    r['complete']=[z['seed'] for z in runs]==SEEDS
    r['ok']=r['complete'] and not r['fail']
    r['front']=False
    r['role']=''
    return r

def encode(car,x,stage):
    parts=settings(car)
    for i,(a,t) in enumerate([(car.front_suspension,car.front_tire),(car.rear_suspension,car.rear_tire)]):
        d=a.damper
        parts[i]+=[t.width*1000,t.k_vertical/1000,d.v_knee_comp,d.v_knee_reb,d.hs_ratio_comp,d.hs_ratio_reb]
    return dict(id=digest(json.dumps(asdict(car),sort_keys=True).encode())[:12],x=x,stage=stage,
                parts=parts,bias=car.brake_bias_front,runs=[])

def warm(pid):
    page=(ROOT/'results/study/Chassis-R2.html').read_text()
    d=json.JSONDecoder().raw_decode(page.split('const db=',1)[1])[0]
    pts=[p for p in d['platforms'][pid]['points'] if p.get('allPass')]
    ordered=[]
    for k in (0,5,2,1,3,4):
        for p in sorted(pts,key=lambda p:p['y'][k]):
            if p not in ordered:
                ordered.append(p);break
    return [p['x']+[p['x'][6]]+[.5]*7 for p in ordered]

def score(y,req):
    # Predicted normalized worst violations take precedence over soft preferences.
    y=np.asarray(y)
    cv=np.maximum(y[:,4:],0).sum(1)
    r=y[:,0]/req['comfort']
    c=y[:,1]/req['budget']
    z=np.c_[r,c,y[:,2]/10,y[:,3]/.4]
    penalty=100*(cv+np.maximum(r-1,0)+np.maximum(c-1,0))
    return penalty[:,None]+z@np.array([[.70,.12,.10,.08],[.18,.68,.08,.06],[.22,.15,.53,.10],[.35,.3,.15,.2]]).T

def features(r):return [r['ride'],r['cost'],r['peak'],r['load'],*r['worst']]

def diverse(y,req,n):
    scores=score(y,req)
    ids=[]
    for i in range(min(n,len(y))):
        ids.append(next(int(j) for j in np.argsort(scores[:,i%4],kind='stable') if j not in ids))
    return ids

def propose(records,req,rng,iteration):
    X=np.array([r['x'] for r in records])
    y=np.array([features(r) for r in records])
    model=ExtraTreesRegressor(n_estimators=80,random_state=891+iteration,n_jobs=1).fit(X,y)
    leaders=X[diverse(y,req,6)]
    candidates=np.clip(leaders[rng.integers(len(leaders),size=384)]+rng.normal(0,.13/(1+iteration*.5),(384,DIM)),0,1)
    candidates=np.vstack([candidates,rng.random((128,DIM))])
    candidates[:,17:]=np.rint(candidates[:,17:]*2)/2
    predictions=model.predict(candidates)
    chosen=diverse(predictions,req,7)
    dist=np.linalg.norm(candidates[:,None]-X,axis=2).min(1)
    chosen.append(next(i for i in np.argsort(-dist) if i not in chosen))
    return candidates[chosen].tolist()

def choose(records,req):
    good=[r for r in records if r['ok']]
    for r in good:
        r['front']=False;r['role']=''
    if not good:return []
    y=np.array([features(r)[:4] for r in good])
    front=[r for r,b in zip(good,is_pareto_efficient(y)) if b]
    for r in front:r['front']=True
    picked=[]
    for role,key in [('综合折中',lambda r:score([features(r)],req)[0,3]),('舒适优先',lambda r:r['ride']),
                     ('成本优先',lambda r:r['cost']),('冲击优先',lambda r:r['peak'])]:
        r=min(front,key=key)
        r['role']=(r['role']+' / ' if r['role'] else '')+role
        if r not in picked:picked.append(r)
    for r in sorted(front,key=lambda r:r['load']):
        if len(picked)>=4:break
        if r not in picked:r['role']='动轮载对照';picked.append(r)
    return picked

def search(request,log=print,*,twin=None,pressure=None,policy=None):
    req,base,prof=parse(request)
    if twin is not None:
        if (req['mass'],req['payload'])!=(twin.curb_mass,twin.max_payload_mass) or pressure is None:
            raise ValueError('孪生质量、载荷或轮胎试验范围缺失或不一致')
        base=twin
    seed=52107
    rng=np.random.default_rng(seed)
    records=[]
    warm_x=warm(req['platform']) if policy is None else policy.starts()
    pool=ProcessPoolExecutor(3) if req['platform']=='sightseeing' else None
    def run(items,road):
        for start in range(0,len(items),6):
            portion=items[start:start+6]
            cars=[base if r['x'] is None else design(base,r['x']) for r in portion]
            for r,rep in zip(portion,batch(cars,prof,road,pool),strict=True):
                r['runs'].append(raw(rep,road))
                summarize(r,req)
    def add(points,stage):
        if twin is not None:
            # Keep the tested tire geometry and interpolate pressure only.
            points=np.array(points,float).reshape(-1,DIM)
            points[:,17:20]=.5
            for j,tire in enumerate([base.front_tire,base.rear_tire]):
                lo,hi=(np.array(pressure[j])/tire.inflation_pressure_bar-.75)/.60
                points[:,8+j]=np.clip(points[:,8+j],max(0.,lo),min(1.,hi))
            points=points.tolist()
        new=[encode(design(base,x),x,stage) for x in points]
        run(new,SEEDS[0])
        records.extend(new)
        log(f'{stage} · {len(records)} 个设计，单路面满足全部条件 {sum(not r["fail"] for r in records)} 个')
    try:
        ref=encode(base,None,'输入基型')
        run([ref],SEEDS[0])
        add(warm_x,'历史起点复算')
        initial=24 if policy is None else 12
        add(qmc.LatinHypercube(DIM,seed=seed).random(initial-len(warm_x)).tolist(),'分层采样')
        if policy is None:
            for i in range(2):add(propose(records,req,rng,i),f'代理搜索 {i+1}')
        else:
            for i in range(3):add(policy.propose(records,req,rng),f'贝叶斯搜索 {i+1}')
        pool_ok=[r for r in records if not r['fail']]
        candidates=[pool_ok[i] for i in diverse([features(r) for r in pool_ok],req,10)] if pool_ok else []
        for road in SEEDS[1:]:
            run([ref,*candidates],road)
            log(f'复核路面 {road} · 含基型 {len(candidates)+1} 个方案')
    finally:
        if pool:pool.shutdown()
    selected=choose(records,req)
    return dict(request=req,baseline=ref,records=records,selected=[r['id'] for r in selected],
        scenario=asdict(prof),turn_kmh=min(8,max(2,prof.jturn_speed_fraction*base.max_speed_kmh/3.6))*3.6,
        seeds=SEEDS,search_seed=seed,features=FEATURES,constraints=CONSTRAINT_NAMES,provenance='SIM-L2',assumed=True)

def snapshot(req,dest):
    dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    data=search(req,lambda s:print(s,flush=True))
    (dest/'result.json').write_text(json.dumps(data,ensure_ascii=False,allow_nan=False))
    print('通过复核',sum(r['ok'] for r in data['records']),data['selected'],flush=True)
    return data
