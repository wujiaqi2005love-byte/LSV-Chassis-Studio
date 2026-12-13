"""Build a portable replay using the existing nonlinear solver and scenario generator."""
from pathlib import Path
import argparse,json,hashlib,webbrowser,tempfile,os
from dataclasses import replace
import numpy as np
from app.catalog import evaluate,prepare,assemble,ROADS
from experiments.report import ROOT,settings
from experiments.roads import frozen
from lsvchassis.dynamics import VehicleConfig
from lsvchassis.dynamics.base import CORNERS
from lsvchassis.doe.design import perturb_config
from lsvchassis.accelerated.batch import simulate
from lsvchassis.metrics import ChassisPerformanceEvaluator
from lsvchassis.metrics.vibration import evaluate_random_road_vibration

def trace(req,res,prof,random):
    model=req[0]
    o=res.outputs
    seat=o['a_s']-prof.worst_seat_x_from_cg_m*o['pitch_acc']+prof.worst_seat_y_from_cg_m*o['roll_acc']
    j=np.stack([o['jounce_'+c] for c in CORNERS],axis=1)*1000
    force=np.stack([o['F_z_'+c] for c in CORNERS],axis=1)
    v=model.speed_mps
    road_s=np.arange(-model.L-4,v*res.t[-1]+5,.04)
    zl,zr,*_=model.road.eval_spatial(road_s)
    z=np.column_stack([res.states[:,:7],seat,j,force])
    if not np.isfinite(z).all():raise ValueError('Invalid solver output')
    peak=int(np.argmax(abs(seat)))
    sample=np.unique(np.r_[np.arange(0,len(res.t),5 if random else 4),len(res.t)-1,peak,j.argmax(0),force.argmin(0)])
    lift=[]
    for col in force.T:
        change=np.diff(np.r_[0,(col<=1e-6).astype(int),0])
        start,end=np.where(change==1)[0],np.where(change==-1)[0]
        events=[]
        for a,b in zip(start,end,strict=True):
            sample=np.union1d(sample,np.clip([a-1,a,b-1,b],0,len(res.t)-1))
            events.append([float(res.t[a]),float((b-a)*res.t[1]*1000)])
        lift.append(events)
    data=dict(lift=lift,v=v,a=model.a,duration=res.t[-1],step=res.t[1],n=len(res.t),peakTime=res.t[peak],
        maxAcc=abs(seat[peak]),maxRoll=max(abs(o['roll_deg'])),maxPitch=max(abs(o['pitch_deg'])),
        maxJ=j.max(0).tolist(),minF=force.min(0).tolist(),s0=road_s[0],ds=.04,
        road=np.round(np.column_stack([zl,zr])*1000,2).tolist(),
        frames=np.round(np.column_stack([res.t[sample],z[sample]]),7).tolist())
    if random:
        data['wk']=evaluate_random_road_vibration(res.t,o['a_s'],o['pitch_deg'],o['roll_deg'],
          o['pitch_acc'],o['roll_acc'],prof.worst_seat_x_from_cg_m,prof.worst_seat_y_from_cg_m).iso2631_wk_seat_rms_mps2
    return data

def car_data(car,name,key,seed,checks,price,kind,options):
    ev=ChassisPerformanceEvaluator.for_config(car)
    if options: ev.profile=replace(ev.profile,**options)
    prof=ev.profile
    runs=[]
    for load in (0,.5,1.):
        g=ev.l2_stages(car,load,seed)
        req=next(g)
        rr=next(simulate([req],'cpp'))
        obstacle=g.send(rr)
        ro=next(simulate([obstacle],'cpp'))
        runs.append([trace(req,rr,prof,True),trace(obstacle,ro,prof,False)])
        g.close()
    avg=float(np.mean([r[0]['wk'] for r in runs]))
    if checks and not options and seed==42 and not np.isclose(avg,checks['ride'],rtol=1e-6,atol=1e-7):
        raise ValueError((key,avg,checks['ride']))
    return dict(name=name,key=key,vehicle=car.platform_id,wheelbase=car.wheelbase,parts=settings(car),
        tires=[car.front_tire.width,car.rear_tire.width],mass=car.curb_mass,payload=car.max_payload_mass,
        limits=[a.spring.jounce_travel*1000 for a in (car.front_suspension,car.rear_suspension)],
        grade=prof.road_class,height=prof.obstacle_height_m,width=prof.obstacle_width_m,oneSide=prof.obstacle_asymmetric,
        runs=runs,avg=avg,price=price,costKind=kind,checks=checks if seed==42 and not options else None)

def catalog_cases(folder,data):
    car,rec,_,_=prepare(folder)
    cases=[]
    for p in data['pairs']:
        parts=p['parts']
        cfg=assemble(car,parts)
        name=' / '.join(z['sku'] for z in parts) if parts else '输入基型'
        checks=dict(ride=p['roads'][0][0],worst=p['worst'],passed=p['passed'],count=len(data['seeds']))
        cases.append((cfg,name,p['id'],checks,p['price'],'四支报价 ¥'))
    return dict(title='零件目录 · '+rec['record_id'],cases=cases,source=rec['source'])

def study_cases():
    m,_=frozen()
    data=json.JSONDecoder().raw_decode((ROOT/'results/study/Chassis-R2.html').read_text().split('const db=',1)[1])[0]
    if data['source']!=m['source'] or data['audit']['trials']!=m['trials']:raise ValueError('Stale study')
    groups=[]
    for pid,title in zip(['golf_cart','sightseeing','beach_buggy','offroad_single'],['高尔夫球车','景区观光车','沙滩车','单人越野车']):
        base=VehicleConfig.from_yaml(ROOT/f'configs/platforms/{pid}.yaml')
        pool=[p for p in data['platforms'][pid]['points'] if p.get('allPass')]
        low=min(pool,key=lambda p:p['y'][0])
        cheap=min((p for p in pool if p!=low),key=lambda p:p['y'][5])
        cases=[(base,'原始基型','base',None,None,'估算底盘 $')]
        for name,p in [('低振动候选',low),('成本对照',cheap)]:
            checks=dict(ride=p['y'][0],worst=np.max([t['g'] for t in p['roads']],axis=0).tolist(),passed=5,count=5)
            cases.append((perturb_config(base,np.array(p['x'])),name,p['id'],checks,p['y'][5],'估算底盘 $'))
        groups.append(dict(title=title,cases=cases,source='DEMO'))
    return groups

def build(folder=None,seed=42,options=None):
    if folder:
        groups=[catalog_cases(folder,evaluate(folder))]
    else:
        groups=study_cases()
        path=ROOT/'catalog/example'
        data=json.loads((ROOT/'results/catalog/demo/catalog.json').read_text())
        for k,h in data['hashes'].items():
            if hashlib.sha256((path/(k+'.csv')).read_bytes()).hexdigest()!=h:raise ValueError('Demo data changed')
        demo=catalog_cases(path,data)
        demo['cases'].sort(key=lambda c:(c[2]!='c8ce07dc40227724',c[2]!='bad45cb308298681'))
        groups.append(demo)
    for group in groups:
        group['cars']=[car_data(*c[:3],seed,*c[3:],options) for c in group.pop('cases')]
        print(group['title'],len(group['cars']),flush=True)
    return dict(groups=groups,seed=seed,options=options or {},source='SIM-L2')

def save(data,out):
    out.mkdir(exist_ok=True,parents=True)
    payload=json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<','\\u003c')
    page=(ROOT/'app/drive.html').read_text().replace('__DRIVE__',payload)
    target=out/'Drive.html'
    target.write_text(page)
    return target

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--folder',type=Path)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--height-mm',type=float)
    parser.add_argument('--obstacle-kmh',type=float)
    parser.add_argument('--grade',choices=list('BCDE'))
    parser.add_argument('--demo',action='store_true')
    args=parser.parse_args()
    opts={}
    if args.height_mm is not None:
        if not 1<=args.height_mm<=200:parser.error('height-mm 1..200')
        opts['obstacle_height_m']=args.height_mm/1000
    if args.obstacle_kmh is not None:
        if not 3<=args.obstacle_kmh<=40:parser.error('obstacle-kmh 3..40')
        opts['obstacle_speed_mps']=args.obstacle_kmh/3.6
    if args.grade:opts['road_class']=args.grade
    root=ROOT/'results/drive'
    root.mkdir(exist_ok=True,parents=True)
    if args.demo and (opts or args.folder or args.seed!=42):parser.error('Do not overwrite demo')
    dest=root if args.demo else Path(tempfile.mkdtemp(prefix='run-',dir=root))
    target=save(build(args.folder,args.seed,opts),dest)
    print(target)
    if not os.getenv('LSV_NO_BROWSER'):webbrowser.open(target.as_uri())
