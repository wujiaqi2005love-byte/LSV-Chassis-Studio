"""R6 offline identification. Holdout signals never enter the optimizer."""
import copy, csv, re, hashlib
from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits
from app.intake import build
from app.inverse import SCENARIO_PROFILES
from lsvchassis.dynamics.base import CORNERS
from lsvchassis.dynamics.full_vertical_7dof import FullVehicle7DOFVertical
from lsvchassis.dynamics.road import RoadProfile
from lsvchassis.accelerated.batch import simulate
from lsvchassis.metrics.vibration import apply_iso2631_filter

FILES=('vehicle.csv','axles.csv','damper.csv','tire.csv','runs.csv','telemetry.csv')
INDEX=['run','split','speed_kmh','load_fraction']
CHANNELS=['seat_m_s2']+['jounce_'+c+'_mm' for c in CORNERS]+['Fz_'+c+'_N' for c in CORNERS]
HEADER=['run','t_s','road_L_mm','road_R_mm',*CHANNELS]
SCALE=np.array([.15]+[1.5]*4+[60.]*4)
GROUPS=[slice(0,1),slice(1,5),slice(5,9)]

@dataclass
class Run:
    name:str
    split:str
    speed:float
    load:float
    t:np.ndarray
    road:np.ndarray
    y:np.ndarray
    @property
    def dt(self):return self.t[-1]/(len(self.t)-1)
    @property
    def use(self):return self.t>=1.-1e-8

def rows(path,header):
    with path.open(encoding='utf-8-sig',newline='') as f:
        it=csv.reader(f)
        if next(it,None)!=header:raise ValueError(path.name+' 表头与模板不一致')
        for i,row in enumerate(it,2):
            if len(row)!=len(header) or not all(row):raise ValueError(f'{path.name} 第 {i} 行缺项或多列')
            yield row

def load_runs(folder,car):
    ids={}
    for name,split,v,l in rows(folder/'runs.csv',INDEX):
        if name in ids or not re.fullmatch('[A-Za-z0-9_-]{1,32}',name):raise ValueError('试车编号重复或格式错误')
        if split not in ('fit','test') or not 3.6<=float(v)<=car.max_speed_kmh or not 0<=float(l)<=1:
            raise ValueError(name+' 分组、速度或载荷无效')
        ids[name]=(split,float(v),float(l),[])
    if not 3<=len(ids)<=12:raise ValueError('请提供 3–12 段独立试车')
    for name,*values in rows(folder/'telemetry.csv',HEADER):
        if name not in ids:raise ValueError('遥测编号未登记')
        buf=ids[name][3]
        if len(buf)>=12001:raise ValueError('单段采样点过多')
        buf.append([float(z) for z in values])
    runs=[]
    seen=set()
    for name,(split,v,l,buf) in ids.items():
        a=np.asarray(buf)
        if len(a)<301 or not np.isfinite(a).all():raise ValueError(name+' 样本过少或非有限值')
        t,road,y=a[:,0],a[:,1:3],a[:,3:]
        if not 3<=t[-1]<=30 or not 100-1e-5<=(len(t)-1)/t[-1]<=400+1e-5 or not np.allclose(t,np.linspace(0,t[-1],len(t)),rtol=0,atol=1e-6):
            raise ValueError(name+' 时间须从零开始，等间隔 100–400 Hz，时长 3–30 s')
        if np.max(abs(road))>500 or np.max(abs(road[0]))>1 or np.std(road[t>=1],axis=0).min()<.5:
            raise ValueError(name+' 路面起点、单位或激励不足')
        if np.max(abs(y[:,0]))>200 or abs(y[:,0].mean())>1 or abs(y[:,1:5]).max()>500 or y[:,5:].min()<-5:
            raise ValueError(name+' 请检查重力扣除、位移单位和轮载符号')
        weight=(car.curb_mass+l*car.max_payload_mass)*9.81
        if abs(y[:,5:].sum(1).mean()/weight-1)>.12 or np.any(y.std(0)<1e-6):
            raise ValueError(name+' 轮载与质量不符或传感器无变化')
        for z in (road,y):
            key=hashlib.sha256(np.round(z,5).tobytes()).digest()
            if key in seen:raise ValueError('重复路面或响应，须使用独立试车')
            seen.add(key)
        runs.append(Run(name,split,v,l,t,road,y))
    train=[r for r in runs if r.split=='fit']
    if len(train)<2 or len(train)==len(runs) or len({(r.speed,r.load) for r in train})<2:
        raise ValueError('至少两种 fit 工况和一段独立 test')
    return runs

def predict(car,r,profile):
    v=r.speed/3.6
    road=RoadProfile(r.name,r.t*v,r.road[:,0]/1000,r.road[:,1]/1000)
    model=FullVehicle7DOFVertical(car,r.load,True,road,v)
    stride=int(np.ceil(r.dt*400-1e-8))
    o=next(simulate([(model,r.t[-1],r.dt/stride,None)],'cpp')).outputs
    seat=o['a_s']-profile.worst_seat_x_from_cg_m*o['pitch_acc']+profile.worst_seat_y_from_cg_m*o['roll_acc']
    return np.column_stack([seat,*[o['jounce_'+c]*1000 for c in CORNERS],*[o['F_z_'+c] for c in CORNERS]])[::stride]

def scaled(base,x):
    car=copy.deepcopy(base)
    for i,a in enumerate(('front','rear')):
        ax=getattr(car,a+'_suspension')
        tire=getattr(car,a+'_tire')
        ax.spring.k_linear*=float(x[i])
        ax.damper.c_comp_ls*=float(x[i+2])
        ax.damper.c_reb_ls*=float(x[i+2])
        tire.k_carcass*=float(x[i+4])
        tire.k_pressure_coeff*=float(x[i+4])
    return car

def rms(z):return float(np.sqrt(np.mean(z*z)))
def wk(r,y):return rms(apply_iso2631_filter(y[:,0],r.dt,kind='Wk')[r.use])

def identify(base,train,profile):
    if any(r.split!='fit' for r in train):raise ValueError('验证数据禁止参与拟合')
    def residual(x):
        car=scaled(base,x)
        return np.concatenate([((predict(car,r,profile)-r.y)[r.use][::max(1,round(.01/r.dt))]/SCALE).ravel() for r in train])
    with threadpool_limits(1):
        opt=least_squares(residual,np.ones(6),bounds=(.65,1.35),loss='soft_l1',diff_step=1e-4,max_nfev=32)
    cond=float(np.linalg.cond(opt.jac))
    return scaled(base,opt.x),dict(scales=opt.x.tolist(),steps=opt.nfev,condition=cond if np.isfinite(cond) else None,
        converged=bool(opt.success),edge=bool(np.max(abs(opt.x-1))>.345))

def calibrate(folder):
    base,bench,vehicle=build(folder)
    if not re.fullmatch('[A-Za-z0-9_-]{1,48}',vehicle['record_id']):raise ValueError('车辆编号限英文、数字、下划线和短横线')
    p=SCENARIO_PROFILES[vehicle['platform']]
    runs=load_runs(folder,base)
    train=[r for r in runs if r.split=='fit']
    car,fit=identify(base,train,p)
    fitted={r.name:predict(car,r,p) for r in runs}
    bias=float(np.median([wk(r,r.y)-wk(r,fitted[r.name]) for r in train]))
    issues=[]
    for a,z in bench.items():
        if any(z[k]['rmse_N']>60 for k in ('comp','reb')) or z['tire_rmse_N_mm']>5:
            issues.append(a+' 台架拟合误差过大')
    if not fit['converged'] or fit['edge'] or fit['condition'] is None or fit['condition']>1000:
        issues.append('辨识未收敛、接近边界或参数相关性过高')
    metrics=[]
    traces=[]
    for r in runs:
        ys=[r.y,predict(base,r,p),fitted[r.name]]
        w=[wk(r,z) for z in ys]
        w.append(max(0,w[2]+bias))
        err=[[rms((z-r.y)[r.use,g]) for g in GROUPS] for z in ys[1:]]
        metrics.append(dict(run=r.name,split=r.split,kmh=r.speed,load=r.load,wk=w,rmse=err))
        if r.split=='test':
            limits=[max(.22,.3*rms(r.y[r.use,0])),3,.08*r.y[:,5:].mean()]
            if any(b>limit or b>a*1.05+tol for a,b,limit,tol in zip(*err,limits,[.01,.1,5])):
                issues.append(r.name+' 时域误差过大或恶化')
            if abs(w[3]-w[0])>min(max(.08,.15*w[0]),abs(w[1]-w[0])+.01,abs(w[2]-w[0])+.01):
                issues.append(r.name+' Wk 偏差修正未通过验证')
        step=max(1,len(r.t)//1000)
        traces.append(dict(run=r.name,t=r.t[::step].tolist(),series=[z[::step].T.round(5).tolist() for z in ys]))
    return car,dict(vehicle=vehicle,bench=bench,fit=fit,bias=bias,issues=issues,runs=metrics,
        seat_xy_m=[p.worst_seat_x_from_cg_m,p.worst_seat_y_from_cg_m]),traces
