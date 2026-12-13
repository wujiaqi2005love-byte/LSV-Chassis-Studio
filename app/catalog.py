"""R3 discrete coilover catalogue, independent of the original study cache."""
import csv,copy,hashlib,json,os,re,sys,tempfile,webbrowser
from pathlib import Path
from itertools import product
from dataclasses import asdict
import numpy as np
from app.intake import build,ROOT,AXLES,HEADERS
from lsvchassis.accelerated.batch import evaluate_batch
from lsvchassis.metrics import OBJECTIVE_NAMES,CONSTRAINT_NAMES
from lsvchassis.metrics.pareto import is_pareto_efficient

ROADS=(42,701,702,703,704)
SCHEMA={
'fitment':'record_id axle mount min_eye_mm max_eye_mm max_od_mm arb_Nm_rad jounce_mm preload_mm front_bias',
'parts':'source supplier sku axle mount closed_mm open_mm od_mm spring_N_mm comp_Ns_m reb_Ns_m comp_knee_m_s reb_knee_m_s comp_ratio reb_ratio unit_CNY stock',
'observations':'source pair_id batch split seat_wk_m_s2'}
TEXT={'record_id','axle','mount','source','supplier','sku','pair_id','batch','split'}
def rows(folder,name):
    with (folder/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        if reader.fieldnames!=SCHEMA[name].split():raise ValueError(name+' 表头不匹配')
        data=list(reader)
    for i,r in enumerate(data,2):
        for k,v in r.items():
            err=f'{name} 第 {i} 行 {k} 无效'
            if k is None or not v or not v.strip(): raise ValueError(err)
            if k in TEXT:
                if not re.fullmatch(r'[\w][\w .+-]{0,79}',v.strip()):raise ValueError(err)
                r[k]=v.strip()
            else:
                r[k]=float(v)
                if not np.isfinite(r[k]) or r[k]<0 or (r[k]==0 and k not in ('stock','arb_Nm_rad','preload_mm')):raise ValueError(err)
    return data

def prepare(folder):
    car,fit,vehicle=build(folder)
    spec=rows(folder,'fitment')
    if len(spec)!=2 or {r['axle'] for r in spec}!=set(AXLES):raise ValueError('每轴一条安装记录')
    if spec[0]['front_bias']!=spec[1]['front_bias'] or spec[0]['front_bias']>=1:raise ValueError('制动分配输入不一致或越界')
    car.brake_bias_front=spec[0]['front_bias']
    for r in spec:
        if r['record_id']!=vehicle['record_id'] or r['min_eye_mm']>=r['max_eye_mm']:raise ValueError('车辆编号或安装长度不匹配')
        ax=getattr(car,r['axle']+'_suspension')
        ax.anti_roll_bar_k=r['arb_Nm_rad']
        ax.spring.jounce_travel=r['jounce_mm']/1000
        ax.spring.preload_deflection=r['preload_mm']/1000
    return car,vehicle,fit,{r['axle']:r for r in spec}

def screen(parts,spec,source):
    seen=set()
    accepted={a:[] for a in AXLES}
    rejected=[]
    for p in parts:
        a=p['axle']
        code=(p['supplier'],p['sku'])
        if code in seen or a not in AXLES or source!=p['source']:raise ValueError('零件重复、轴位或来源错误 '+str(code))
        seen.add(code)
        if p['closed_mm']>=p['open_mm'] or not p['stock'].is_integer() or max(p['comp_ratio'],p['reb_ratio'])>1:
            raise ValueError('目录数据无效 '+str(code))
        r=spec[a]
        reasons=[msg for bad,msg in [(p['mount']!=r['mount'],'接口不同'),(p['closed_mm']>r['min_eye_mm'],'压缩长度不足以覆盖安装范围'),
             (p['open_mm']<r['max_eye_mm'],'伸长长度不足'),(p['od_mm']>r['max_od_mm'],'外径超限'),(p['stock']<2,'库存不足两件')] if bad]
        if reasons:rejected.append(dict(part=p,reasons=reasons))
        else:accepted[a].append(p)
    return accepted,rejected

def assemble(base,parts):
    car=copy.deepcopy(base)
    for p in parts:
        ax=getattr(car,p['axle']+'_suspension')
        ax.spring.k_linear=p['spring_N_mm']*1000
        d=ax.damper
        for side in ('comp','reb'):
            setattr(d,'c_'+side+'_ls',p[side+'_Ns_m'])
            setattr(d,'v_knee_'+side,p[side+'_knee_m_s'])
            setattr(d,'hs_ratio_'+side,p[side+'_ratio'])
    return car

def error_study(obs,pairs,source):
    if not obs:return None
    lookup={p['id']:p['mean'][0] for p in pairs}
    groups={'fit':{},'holdout':{}}
    batches={}
    for r in obs:
        key,split,b=r['pair_id'],r['split'],r['batch']
        if r['source']!=source or key not in lookup or split not in groups:raise ValueError('观测来源、方案或分组不匹配')
        if b in batches and batches[b]!=split:raise ValueError('同一试验批次不能跨组')
        batches[b]=split
        if (key,b) in groups[split]:raise ValueError('同一批次同一方案只填一次汇总值')
        groups[split][key,b]=r['seat_wk_m_s2']-lookup[key]
    if {x for x,b in groups['fit']}&{x for x,b in groups['holdout']}:raise ValueError('同一方案不能跨组')
    if min(len({x for x,b in g}) for g in groups.values())<2:raise ValueError('标定与留出各需至少两个不同方案')
    offset=float(np.median(list(groups['fit'].values())))
    e=np.array(list(groups['holdout'].values()))
    return dict(offset=offset,fit=len(groups['fit']),holdout=len(e),before=float(np.mean(e**2)**.5),
        after=float(np.mean((e-offset)**2)**.5),observations=obs)

def evaluate(folder):
    base,rec,fit,spec=prepare(folder)
    accepted,rejected=screen(rows(folder,'parts'),spec,rec['source'])
    if not rejected and not any(accepted.values()):raise ValueError('零件目录为空')
    if len(accepted['front'])*len(accepted['rear'])>24:raise ValueError('此本地小批次超过 24 种组合，请缩小输入目录')
    combos=list(product(*(accepted[a] for a in AXLES)))
    cars=[base]+[assemble(base,c) for c in combos]
    values=[]
    for seed in ROADS:
        row=[]
        for start in range(0,len(cars),6):
            reports=evaluate_batch(cars[start:start+6],seed,'cpp')
            for report in reports:row.append([*report.objectives[:5],*report.constraints])
        values.append(row)
    y=np.array(values)
    if y.shape!=(len(ROADS),len(cars),14) or not np.isfinite(y).all():raise ValueError('仿真响应无效')
    pairs=[]
    for j,parts in enumerate([(),*combos]):
        key=hashlib.sha256(json.dumps([asdict(cars[j]),[(p['supplier'],p['sku']) for p in parts]],
            sort_keys=True).encode()).hexdigest()[:16]
        g=y[:,j,5:]
        pairs.append(dict(id=key,parts=parts,price=round(2*sum(p['unit_CNY'] for p in parts),2) if parts else None,
            mean=y[:,j,:5].mean(0).tolist(),worst=g.max(0).tolist(),passed=int((g<=1e-9).all(1).sum()),
            roads=y[:,j].tolist(),front=False))
    valid=[p for p in pairs[1:] if p['passed']==len(ROADS)]
    if valid:
        for p,flag in zip(valid,is_pareto_efficient(np.array([p['mean']+[p['price']] for p in valid]))):
            p['front']=bool(flag)
    obs=rows(folder,'observations') if (folder/'observations.csv').is_file() else []
    return dict(vehicle=rec,spec=spec,fit=fit,provenance='SIM-L2',seeds=ROADS,columns=[*OBJECTIVE_NAMES[:5],*CONSTRAINT_NAMES],
        pairs=pairs,accepted=accepted,rejected=rejected,calibration=error_study(obs,pairs,rec['source']),
        hashes={k:hashlib.sha256((folder/(k+'.csv')).read_bytes()).hexdigest() for k in [*HEADERS,*SCHEMA] if (folder/(k+'.csv')).exists()})

def save(data,dest):
    dest.mkdir(exist_ok=True,parents=True)
    payload=json.dumps(data,ensure_ascii=False,allow_nan=False)
    (dest/'catalog.json').write_text(payload)
    with (dest/'pairs.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['pair_id','front','rear','price_CNY','passes','pareto',*data['columns']])
        for p in data['pairs']:
            w.writerow([p['id'],*([z['supplier']+' / '+z['sku'] for z in p['parts']] or ['base','base']),
                p['price'],p['passed'],p['front'],*p['mean'],*p['worst']])
    html=(ROOT/'app/catalog.html').read_text().replace('__PAYLOAD__',payload.replace('<','\\u003c'))
    (dest/'Catalog.html').write_text(html)
    return dest/'Catalog.html'

if __name__=='__main__':
    data=evaluate(Path(sys.argv[1]))
    output=ROOT/'results/catalog'
    output.mkdir(parents=True,exist_ok=True)
    page=save(data,Path(tempfile.mkdtemp(prefix='case-',dir=output)))
    print(page)
    if not os.getenv('LSV_NO_BROWSER'):webbrowser.open(page.as_uri())
