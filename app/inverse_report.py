"""R5 portable results, printable engineering comparison and R4 replay."""
from pathlib import Path
import json,csv,platform,yaml
from dataclasses import asdict
from html import escape
from importlib.metadata import version
import numpy as np
from app.inverse import ROOT,PRESETS,TITLES,SEEDS,parse,design,digest,encode
from app.drive import car_data,save
from lsvchassis.dynamics import VehicleConfig

OUT=ROOT/'results/inverse'
LABELS=['弹簧刚度 N/mm','低速压缩 N·s/m','低速回弹 N·s/m','防倾杆 N·m/rad','轮距 mm','压缩行程 mm','模拟胎压 bar','预载 mm','轮胎外径 mm','轮胎宽度 mm','轮胎垂向刚度 N/mm','压缩拐点 m/s','回弹拐点 m/s','压缩高速斜率比','回弹高速斜率比']
CONSTRAINTS=['悬架行程','车轮离地','静态稳定','动态载荷转移','制动顺序','离地间隙','安装比','轮胎动载','车身频率']
def picked(data):
    index={r['id']:r for r in data['records']}
    points=[index[k] for k in data['selected']]
    if any(not p['ok'] or not p['complete'] or p['fail'] for p in points):
        raise ValueError('候选未通过复核')
    return [data['baseline'],*points]

def table(headers,rows):
    tr=lambda row,tag:'<tr>'+''.join(f'<{tag}>{escape(str(x))}</{tag}>' for x in row)+'</tr>'
    return '<div class="scroll"><table><thead>'+tr(headers,'th')+'</thead><tbody>'+''.join(tr(r,'td') for r in rows)+'</tbody></table></div>'

def diagnostics(data):
    from collections import Counter
    reasons=Counter(v for r in data['records'] for v in r['fail'])
    return '、'.join(f'{k} {n} 个' for k,n in reasons.most_common()) or '无'

def report(data):
    q=data['request'];s=data['scenario'];rs=picked(data);base=rs[0]
    title=TITLES[q['platform']]
    n=sum(r['complete'] for r in data['records'])
    good=sum(r['ok'] for r in data['records'])
    front=sum(r['front'] for r in data['records'])
    html="""<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>R5 · 工程选型报告</title>
<style>body{max-width:1080px;margin:30px auto;padding:0 20px;color:#193632;font:14px/1.6 system-ui;font-variant-numeric:tabular-nums}
h1,h2,p{margin:10px 0}h2{font-size:18px;margin-top:18px}header{color:#14786b;font-weight:700;border-top:4px solid #237663;padding-top:14px}button{float:right;background:#126456;color:white;border:0;border-radius:6px;padding:9px 14px;cursor:pointer}
table{width:100%;font-size:13px;border-collapse:collapse}th,td{text-align:right;padding:6px;border-bottom:1px solid #d6e4de;white-space:nowrap}th{background:#e5efea}th:first-child,td:first-child{text-align:left}.scroll{overflow:auto}aside{background:#fff2da;padding:12px}small{color:#576c66}
@page{size:A4;margin:12mm}@media print{body{margin:0;padding:0;font-size:10px}button{display:none}.scroll{overflow:visible}th,td{font-size:9px;padding:3px}section{break-before:page}h2{font-size:14px;margin:10px 0 6px}tr{break-inside:avoid}}</style>"""
    html+=f"""<button onclick="window.print()">打印或存为 PDF</button><header>LSV　/　R5　　SIM-L2　·　工程评审</header><h1>{title}底盘逆向设计对比</h1>
<p>整备质量 {q['mass']:g} kg　载荷上限 {q['payload']:g} kg　巡航 {q['speed']:g} km/h　路面 {q['road']} 级　座椅 Wk RMS ≤ {q['comfort']:g} m/s²　底盘估算 ≤ {q['budget']:g} USD</p>
<p>独立越障工况为 {s['obstacle_height_m']*1000:g} mm 高、{s['obstacle_width_m']*1000:g} mm 宽，车速 {s['obstacle_speed_mps']*3.6:g} km/h。转向工况车速 {data['turn_kmh']:g} km/h，转角 {s['jturn_steer_deg']:g}°。</p>
<aside>车型、轮胎参数、成本和阈值均有假设。所有数值为模拟结果。未做零件安装、额定载荷、轮胎许可压力和实车验证，不能直接用于采购或装车。</aside>
<h2>01　筛选结果</h2><p>初筛 {len(data['records'])} 个设计，{n} 个完成五路面仿真，{good} 个达标，其中 {front} 个非支配，列出 {len(rs)-1} 个代表方案。基型单列。</p>"""
    if len(rs)>1:
        win=rs[1]
        html+=f"""<p>综合折中方案 {win['id']} 的最差 Wk RMS 相对基型变化 {win['ride']-base['ride']:+.4f} m/s²，成本变化 {win['cost']-base['cost']:+.2f} USD，越障峰值变化 {win['peak']-base['peak']:+.3f} m/s²。</p>"""
    else:
        html+='<p>本轮未找到同时满足需求的候选。结论仅限已采样方案，未放宽任何阈值。请先检查主要超限项和基型假设。</p>'
    html+=table(['编号','定位','最差 Wk','平均 Wk','冲击峰值','动轮载','USD','未满足项'],[[r['id'],r['role'] or '基型',f"{r['ride']:.4f}",f"{r['mean']:.4f}",f"{r['peak']:.3f}",f"{r['load']:.4f}",f"{r['cost']:.2f}",'、'.join(r['fail']) or '无'] for r in rs])
    html+='<small>Wk 和冲击峰值单位为 m/s²。最差 Wk 取五路面 × 三载荷最大值。动轮载为各路面载荷平均系数中的最大值。成本只计模型定义的底盘物料。</small>'
    html+='<p>已计算工况的超限计数（同一设计可重复计入不同项）　'+diagnostics(data)+'</p>'
    html+='<h2>02　五路面最坏残差</h2>'+table(['约束']+[r['id'] for r in rs],[[f'C{i+1} {name}',*[f"{r['worst'][i]:.6f}" for r in rs]] for i,name in enumerate(CONSTRAINTS)])
    html+='<small>正值大于 1e-9 表示超限，判定使用未舍入数据。综合折中按舒适性、预算、冲击、动轮载分别赋权 35%、30%、15%、20%。</small>'
    html+='<section><h2>03　前后轴设计参数</h2><p>每格依次列前轴 / 后轴。阻尼拐点为轴速绝对值，高速斜率比相对于同向低速斜率。</p>'
    html+=table(['参数']+[r['id'] for r in rs],[[name,*[f"{r['parts'][0][i]:.3f} / {r['parts'][1][i]:.3f}" for r in rs]] for i,name in enumerate(LABELS)]+[['前制动分配比例',*[f"{r['bias']:.4f}" for r in rs]]])
    html+='<h2>04　载荷与路面明细</h2><p>下表为各载荷跨五条路面的最大座椅加权 RMS，以及最差组合。</p>'
    html+=table(['编号','空载','半载','满载','最差种子 / 载荷'],[load_row(r) for r in rs])
    html+='<p>随机路面种子为 '+', '.join(map(str,data['seeds']))+'。轮距会影响左右路面相关性。各设计重复使用相同种子，不能据此推算真实通过率。额外搜索了防倾杆、行程、预载和制动分配，结果是整套方案的联合效果。</p>'
    html+='<p>复核项　□ 轴荷、质心与惯量　□ 阻尼台架曲线　□ 轮胎压力许可与载荷　□ 安装包络　□ 制动及稳定性实测</p><p>工程师 __________________　日期 ______________</p></section></html>'
    if 'twin' in data:
        note=data['twin']
        html=html.replace('<h1>',f"<aside>R6 · {escape(note['source'])} · 固定轮胎尺寸。以下为标定模型原始预测，用户 Wk 上限 {note['target']:.5f}，已预留 {note['margin']:.5f} m/s²。仅供仿真评审。</aside><h1>",1)
    return html

def load_row(r):
    a=np.array([z['wk'] for z in r['runs']]);i,j=np.unravel_index(a.argmax(),a.shape)
    return [r['id'],*[f'{x:.4f}' for x in a.max(0)],str(r['runs'][i]['seed'])+' / '+['空载','半载','满载'][j]]

def replay(data,out,twin=None):
    q,base,prof=parse(data['request'])
    if twin is not None:base=twin
    opts={'road_class':prof.road_class,'cruise_speed_fraction':prof.cruise_speed_fraction}
    cars=[]
    for r in picked(data):
        car=base if r['x'] is None else design(base,r['x'])
        if encode(car,r['x'],r['stage'])['id']!=r['id']:raise ValueError('设计配置已改变')
        key=r['id']
        c=car_data(car,r['role'] or '输入基型',key,SEEDS[0],None,r['cost'],'底盘估算 USD',opts)
        rebuilt=[run[0]['wk'] for run in c['runs']]
        if not np.allclose(rebuilt,r['runs'][0]['wk'],atol=1e-7,rtol=1e-6):raise ValueError('试车结果与复核不一致')
        c['checks']=dict(worst=r['worst'],passed=sum(max(z['constraints'])<=1e-9 for z in r['runs']),count=len(SEEDS))
        cars.append(c)
        if r['ok'] and r['x'] is not None:
            path=out/(key+'.yaml')
            path.write_text(yaml.safe_dump(json.loads(json.dumps(asdict(car))),sort_keys=False))
            if encode(VehicleConfig.from_yaml(path),r['x'],r['stage'])['id']!=key:
                raise ValueError('YAML 配置回读不一致')
    save(dict(groups=[dict(title=TITLES[q['platform']]+(' · R6' if twin is not None else ' · R5'),source=data.get('twin',{}).get('source','DEMO'),cars=cars)],seed=SEEDS[0],options=opts,source='SIM-L2'),out)

def output(data,out,twin=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    (out/'request.json').write_text(json.dumps(data['request'],indent=2))
    (out/'Report.html').write_text(report(data))
    with (out/'designs.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['编号','来源','角色','路面数','达标','非支配','超限','最差Wk','平均Wk','冲击峰值','动轮载','USD','前制动比',*[ax+n for ax in ['前','后'] for n in LABELS],*data['constraints'],*(['修正最差Wk'] if twin is not None else [])])
        for r in [data['baseline'],*data['records']]:
            w.writerow([r['id'],r['stage'],r['role'],len(r['runs']),r['ok'],r['front'],' '.join(r['fail']),r['ride'],r['mean'],r['peak'],r['load'],r['cost'],r['bias'],*r['parts'][0],*r['parts'][1],*r['worst'],*([r['corrected_wk']] if twin is not None else [])])
    replay(data,out,twin)
    paths=[ROOT/'app'/x for x in ('inverse.py','inverse_report.py','drive.py')]+[ROOT/'configs/platforms'/(data['request']['platform']+'.yaml'),ROOT/'results/study/Chassis-R2.html']
    paths+=sorted([*ROOT.glob('src/**/*.py'),*ROOT.glob('src/**/*.cu')])
    info=dict(source=digest(b''.join(p.read_bytes() for p in paths)),python=platform.python_version(),
        versions={k:version(k) for k in ['numpy','scipy','scikit-learn']},provenance='SIM-L2',assumed=True,
        files={p.name:digest(p.read_bytes()) for p in out.iterdir() if p.is_file() and p.name!='manifest.json'})
    (out/'manifest.json').write_text(json.dumps(info,indent=2))
