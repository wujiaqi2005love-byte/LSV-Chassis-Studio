"""Local inputs stay outside the frozen study. No automatic production approvals."""
from pathlib import Path
import csv,json,sys,tempfile,html,webbrowser,os,hashlib
from dataclasses import asdict
import numpy as np
from scipy.optimize import least_squares,nnls
from lsvchassis.dynamics import VehicleConfig
from lsvchassis.dynamics.parameters import DamperParams
from lsvchassis.dynamics.suspension import damper_component_force
from lsvchassis.accelerated.batch import evaluate_batch
from lsvchassis.metrics import OBJECTIVE_NAMES,CONSTRAINT_NAMES
from lsvchassis.metrics.scenarios import SCENARIO_PROFILES

ROOT=Path(__file__).resolve().parents[1]
AXLES=('front','rear')
HEADERS={
'vehicle':['platform','record_id','source','front_axle_kg','rear_axle_kg','payload_kg','wheelbase_mm',
           'front_track_mm','rear_track_mm','cg_height_mm','payload_x_mm','payload_height_mm'],
'axles':['axle','spring_N_mm','motion_ratio','angle_deg','unsprung_kg_corner','spring_track_mm',
         'diameter_mm','width_mm','pressure_bar','pressure_min_bar','pressure_max_bar'],
'damper':['axle','velocity_m_s','force_N'],
'tire':['axle','pressure_bar','stiffness_N_mm']}

def read(folder,name):
    p=folder/(name+'.csv')
    with p.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        if reader.fieldnames!=HEADERS[name]:raise ValueError(p.name+' 表头与模板不同')
        rows=list(reader)
    if not rows:raise ValueError(p.name+' 缺少数据')
    for i,r in enumerate(rows,2):
        if None in r or any(not v or not v.strip() for v in r.values()):raise ValueError(f'{name} 第 {i} 行存在缺项或多余列')
        if 'axle' in r and r['axle'] not in AXLES: raise ValueError('axle 仅允许 front 或 rear')
        for k,v in r.items():
            if k not in ['platform','source','record_id','axle']:
                r[k]=float(v)
                if not np.isfinite(r[k]) or (k not in ('angle_deg','velocity_m_s','force_N') and r[k]<=0):
                    raise ValueError(f'{name} 第 {i} 行 {k} 数值不合法')
    return rows

def fit_damper(v,f,smooth):
    if np.any(v*f<=0):raise ValueError('台架速度和力须同号且非零')
    damper=DamperParams(smooth_transition=smooth)
    errors={}
    for sign,label in [(1,'comp'),(-1,'reb')]:
        use=sign*v>0
        x,y=abs(v[use]),abs(f[use])
        if len(np.unique(x))<6:raise ValueError('每个方向至少需要六个不同速度')
        def residual(z):
            setattr(damper,'c_'+label+'_ls',float(z[0]))
            setattr(damper,'v_knee_'+label,float(z[1]))
            setattr(damper,'hs_ratio_'+label,float(z[2]))
            return damper_component_force(sign*x,damper)*sign-y
        result=least_squares(residual,[np.max(y/x),np.median(x),.4],
            bounds=([0,x.min(),0],[np.inf,x.max(),1]),x_scale='jac',loss='soft_l1',f_scale=10)
        if not result.success:raise ValueError('阻尼拟合未收敛')
        err=residual(result.x)
        errors[label]=dict(rmse_N=float(np.sqrt(np.mean(err**2))),bounds=result.active_mask.tolist(),
                           peak_error_N=float(np.max(abs(err))),count=len(x))
    return damper,errors

def build(folder):
    vehicle,axes,bench,tires=[read(folder,n) for n in HEADERS]
    if len(vehicle)!=1 or len(axes)!=2 or {r['axle'] for r in axes}!=set(AXLES):
        raise ValueError('需要一辆车以及前后轴各一行')
    r=vehicle[0]
    pid=r['platform']
    if pid not in SCENARIO_PROFILES or r['source'] not in ('DEMO','USER_INPUT'):
        raise ValueError('车型或数据来源无效')
    car=VehicleConfig.from_yaml(ROOT/f'configs/platforms/{pid}.yaml')
    car.is_assumed_placeholder=True
    car.display_name=pid+' / '+r['record_id']+' / PARTIAL'
    car.curb_mass=r['front_axle_kg']+r['rear_axle_kg']
    car.wheelbase=r['wheelbase_mm']/1000
    car.cg_a_curb=car.wheelbase*r['rear_axle_kg']/car.curb_mass
    car.cg_h_curb=r['cg_height_mm']/1000
    car.max_payload_mass=r['payload_kg']
    car.nominal_payload_mass=min(car.nominal_payload_mass,car.max_payload_mass)
    car.payload_x_from_front=r['payload_x_mm']/1000
    car.payload_cg_z=r['payload_height_mm']/1000
    if car.payload_x_from_front>car.wheelbase:raise ValueError('当前导入器仅支持载荷重心在两轴之间')
    info={}
    for row in axes:
        a=row['axle']
        axle=getattr(car,a+'_suspension')
        tire=getattr(car,a+'_tire')
        setattr(car,'track_'+a,r[a+'_track_mm']/1000)
        axle.spring_track=row['spring_track_mm']/1000
        axle.spring.k_linear=row['spring_N_mm']*1000
        axle.motion_ratio=row['motion_ratio']
        axle.damper_angle_deg=row['angle_deg']
        axle.unsprung_mass_corner=row['unsprung_kg_corner']
        if abs(axle.damper_angle_deg)>=90 or 2*axle.unsprung_mass_corner>=r[a+'_axle_kg']:
            raise ValueError(a+' 安装角或簧下质量不合理')
        tire.unloaded_radius=row['diameter_mm']/2000
        tire.width=row['width_mm']/1000
        tire.name=a+' / '+r['record_id']
        tire.inflation_pressure_bar=row['pressure_bar']
        rows=[t for t in tires if t['axle']==a]
        p=np.array([t['pressure_bar'] for t in rows])
        k=np.array([t['stiffness_N_mm'] for t in rows])*1000
        if len(np.unique(p))<3 or not (row['pressure_min_bar']<=p.min()<=tire.inflation_pressure_bar<=p.max()<=row['pressure_max_bar']):
            raise ValueError(a+' 胎压数据不足或超出输入许可及试验区间')
        coeff,err=nnls(np.c_[np.ones(len(p)),p],k)
        if min(coeff)<=0:raise ValueError('轮胎刚度线性模型不适用，请核对数据')
        tire.k_carcass,tire.k_pressure_coeff=map(float,coeff)
        rows=[t for t in bench if t['axle']==a]
        axle.damper,info[a]=fit_damper(np.array([t['velocity_m_s'] for t in rows]),
            np.array([t['force_N'] for t in rows]),axle.damper.smooth_transition)
        info[a].update(tire_rmse_N_mm=err/np.sqrt(len(p))/1000,damper=asdict(axle.damper),
                       tire_coeff_N_m=coeff.tolist(),tested_bar=[p.min(),p.max()])
    for load in (0,1):
        state=car.with_load_fraction(load)
        if min(state['a'],state['b'],state['h_sprung'])<=0:raise ValueError('簧上重心越界')
    return car,info,r

def simulate(folder):
    car,fit,record=build(folder)
    seeds=[42,701,702,703,704]
    rows=[]
    for seed in seeds:
        result=evaluate_batch([car],seed,'cpp')[0]
        rows.append([seed,*map(float,result.objectives),*map(float,result.constraints)])
    dest=ROOT/'results/intake'
    dest.mkdir(exist_ok=True,parents=True)
    dest=Path(tempfile.mkdtemp(prefix='case-',dir=dest))
    payload=dict(record=record,fit=fit,columns=['road',*OBJECTIVE_NAMES,*CONSTRAINT_NAMES],rows=rows,
        provenance='SIM-L2',assumed=True,inputs={n:hashlib.sha256((folder/(n+'.csv')).read_bytes()).hexdigest() for n in HEADERS})
    (dest/'review.json').write_text(json.dumps(payload,indent=2,ensure_ascii=False,allow_nan=False))
    car.to_yaml(dest/'partial.yaml')
    page="""<!DOCTYPE html><meta charset=utf-8><title>底盘参数复算</title>
    <style>body{max-width:1040px;margin:4% auto;padding:20px;background:#f6f6ef;color:#183731;font:16px/1.7 system-ui}
    table{border-collapse:collapse;width:100%;background:white}td,th{padding:8px;text-align:right;border-bottom:1px solid #ddd}
    td:first-child{text-align:left}.bad{color:#b53f19}pre{white-space:pre-wrap}</style>"""
    page+='<h1>'+html.escape(car.display_name)+'</h1><p>'+record['source']+' · SIM-L2 · 仅限模型评审。惯量、工况、阈值及未录入项继承基型假设。拟合误差来自拟合样本，未做独立验证。</p>'
    page+='<h2>五条路面下的六项目标和九项最坏载荷残差</h2><table><tr><th>指标</th>'+''.join(f'<th>{s}</th>' for s in seeds)+'</tr>'
    for j,label in enumerate(payload['columns'][1:],1):
        page+=f'<tr><td>{label}</td>'+''.join('<td class="%s">%.6g</td>'%('bad' if j>6 and t[j]>1e-9 else '',t[j]) for t in rows)+'</tr>'
    page+='</table><h2>台架拟合与误差</h2><pre>'+html.escape(json.dumps(fit,indent=2))+'</pre>'
    (dest/'Review.html').write_text(page)
    return dest/'Review.html'

if __name__=='__main__':
    page=simulate(Path(sys.argv[1]))
    print(page)
    if not os.getenv('LSV_NO_BROWSER'):webbrowser.open(page.as_uri())
