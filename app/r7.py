"""R7 knowledge workbench, local-only service and batch build."""
import argparse,csv,json,os,tempfile,threading,webbrowser
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from html import escape
import numpy as np
from threadpoolctl import threadpool_limits
from app.knowledge import index,neighbors,train,condition_plan,Policy
from app.inverse import ROOT,PRESETS,TITLES,parse,search,digest
from app.inverse_report import output,picked,table,LABELS
from app.r6 import save

OUT=ROOT/'results/knowledge'

def plan_request(cases,key,request):
    if key=='new':
        q,car,_=parse(request)
        return q,car,None,None,'SIM'
    c=cases[key]
    if not c['cal']:raise ValueError('请选择有效标定')
    q=c['q'].copy()
    if request is not None:
        if set(request)!={'road','speed','comfort','budget'}:raise ValueError('标定车型只允许调整四项目标')
        q.update(request)
    q,_,_=parse(q)
    cal=c['cal']
    if q['comfort']<=cal['margin']:raise ValueError('Wk 目标低于标定余量')
    return q,c['car'],cal,[cal['bench'][a]['tested_bar'] for a in ('front','rear')],c['source']

def execute(key,request,dest,*,demo=False):
    cases,skipped=index(demo=demo)
    if key=='demo':key=next(k for k,c in cases.items() if c['folder'].name=='demo')
    q,car,cal,pressure,source=plan_request(cases,key,request)
    near=neighbors(cases,car,q,source)
    margin=cal['margin'] if cal else 0.
    bias=cal['bias'] if cal else 0.
    history=[]
    for row in near:
        c=cases[row['key']]
        if not c['cal'] or row['key']==key or row['distance']>.45:continue
        if cal and c['cal']['vehicle']['record_id']==cal['vehicle']['record_id']:continue
        history.extend((r,row['distance']) for r in c['cal']['runs'] if r['split']=='fit')
        if len(history)>=120:break
    plan=condition_plan(q,cal,car.max_speed_kmh,history)
    dest.mkdir(exist_ok=True,parents=True)
    if any(dest.iterdir()):raise ValueError('输出目录须为空')
    with threadpool_limits(1):
        model,cv,n=train(cases,near)
        policy=Policy(cases,near,model,car,pressure)
        result=search(dict(q,comfort=q['comfort']-margin),twin=car if cal else None,pressure=pressure,policy=policy)
    if cal:result['twin']=dict(target=q['comfort'],margin=margin,source=source,bias=bias,pressure=pressure)
    for r in [result['baseline'],*result['records']]:
        r['corrected_wk']=max(0.,r['ride']+bias)
        if r['complete']:
            a=np.array([max(z['wk']) for z in r['runs']])
            r['spread']=dict(min=float(a.min()),max=float(a.max()),sd=float(a.std(ddof=1)))
    summary=dict(target=q,source=source,key=key,near=near,skipped=skipped,cv=cv,training=n,
                 prior_runs=len(history),acquisitions=policy.log,plan=plan,margin=margin,bias=bias)
    result['r7']=summary
    save(dest/'result.json',result)
    save(dest/'knowledge.json',summary)
    with (dest/'next_trials.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=['speed','load','payload','reduction','bias'])
        w.writeheader()
        w.writerows(plan)
    if cal:(dest/'calibrated.yaml').write_bytes((cases[key]['folder']/'calibrated.yaml').read_bytes())
    output(result,dest,twin=car if cal else None)
    finish(result,dest)
    print('R7',dest,result['selected'],flush=True)
    return dest

def finish(result,dest):
    s=result['r7']
    q=s['target']
    rows=picked(result)
    cases=s['near']
    source={'SIM':'仿真基型','DEMO':'合成标定','USER_INPUT':'用户标定'}
    count=sum(r['ok'] for r in result['records'])
    complete=sum(r['complete'] for r in result['records'])
    body=f"""<header>LSV　 /　 R7　　 ENGINEERING KNOWLEDGE</header>
    <h1>{TITLES[q['platform']]} · 方案与下一轮试验</h1>
    <p>{source[s['source']]}　·　整备 {q['mass']:g} kg　载重 {q['payload']:g} kg　目标 {q['speed']:g} km/h　{q['road']} 级路面　Wk ≤ {q['comfort']:g} m/s²　预算 {q['budget']:g} USD</p>
    <div class="cards"><div>历史设计样本<b>{s['training']}</b></div><div>本轮初筛<b>{len(result['records'])}</b></div><div>达标 / 完整复核<b>{count} / {complete}</b></div><div>代表方案<b>{len(rows)-1}</b></div></div>
    <h2>01　候选与道路波动</h2><p>每条随机路面取三档载荷中最大的 Wk。横条显示五个种子的范围，点为均值，虚线为扣除标定余量后的上限。单位 m/s²。</p>"""
    upper=max([r['ride'] for r in rows]+[result['request']['comfort']])*1.05
    for r in rows:
        spread=r['spread']
        mean=np.mean([max(z['wk']) for z in r['runs']])
        body+=f"""<div class="range"><code>{r['id']}</code><div class="track"><span style="left:{100*spread['min']/upper}%;width:{100*(spread['max']-spread['min'])/upper}%"></span><i style="left:{100*mean/upper}%"></i><u style="left:{100*result['request']['comfort']/upper}%"></u></div><small>{spread['min']:.4f} – {spread['max']:.4f}</small></div>"""
    body+=table(['编号','方案','来源','最差 Wk','修正 Wk','道路标准差','成本 USD','超限项'],[
        [r['id'],r['role'] or '输入基型',r['stage'],f"{r['ride']:.4f}",f"{r['corrected_wk']:.4f}",f"{r['spread']['sd']:.4f}",f"{r['cost']:.2f}",'、'.join(r['fail']) or '无'] for r in rows])
    body+=f"""<p>Wk 偏差 {s['bias']:+.4f} m/s²，筛选预留 {s['margin']:.4f} m/s²。五路面波动只描述仿真敏感性，无法据此推断实车可靠性。</p>"""
    if len(rows)==1:body+='<aside>本轮无达标候选。请查看设计总表中的超限项。</aside>'
    body+='<details><summary>前轴 / 后轴参数</summary>'+table(['参数']+[r['id'] for r in rows],
        [[label,*[f"{r['parts'][0][i]:.3f} / {r['parts'][1][i]:.3f}" for r in rows]] for i,label in enumerate(LABELS)])+'</details>'
    body+=f"""<h2>02　下一轮试验优先级</h2><p>按速度与载荷网格的预计剩余方差降幅逐项选择。已排除本车登记过的工况。相似车辆贡献 {s['prior_runs']} 段训练记录。无训练数据时按空间覆盖推荐。</p>"""
    body+=table(['顺序','速度 km/h','载荷比例','载重 kg','预计方差降幅','估计 Wk 偏差'],[[i+1,f"{z['speed']:.3f}",f"{z['load']:.0%}",f"{z['payload']:.1f}",f"{z['reduction']:.1%}",'暂无' if z['bias'] is None else f"{z['bias']:+.4f}"] for i,z in enumerate(s['plan'])])
    body+='<aside>试验优先级仅供工程评审。方差降幅取决于核函数假设，不代表实际误差降幅。请先评估工况可行性，再采集数据，并另留独立验证段。</aside>'
    body+='<h2>03　相似车型与来源</h2><p>按质量、载重、几何、速度和路面等级的对数距离排序。距离越小越接近。标定车本身可作为历史起点。</p>'
    body+=table(['车型','来源','记录','整备 / 载重 kg','速度 / 路面','距离','设计数'],[[TITLES[r['platform']],source[r['source']],r['vehicle'],f"{r['mass']:g} / {r['payload']:g}",f"{r['speed']:g} / {r['road']}",f"{r['distance']:.3f}",r['count']] for r in cases])
    body+=f"<p>索引跳过 {len(s['skipped'])} 份重复或不完整记录，原因见 knowledge.json。</p>"
    body+='<h2>04　跨车型迁移检验</h2><p>轮流留出一种车型，用其余三类的固定 R5 数据训练。预测量是首条路面设计 Wk 与对应基型 Wk 的比值。表内列出平均绝对误差，越低越好。</p>'
    body+=table(['留出车型','样本','训练集均值基线','极端随机树'],[[TITLES[pid],v['n'],f"{v['constant']:.4f}",f"{v['mae']:.4f}"] for pid,v in s['cv'].items()])
    body+='<p>历史预测只调整提案次序。候选需经过五路面、三载荷和九项模型约束复核。全部数据为模型输出，实车表现仍待验证。</p>'
    (dest/'Knowledge.html').write_text((ROOT/'app/knowledge.html').read_text().replace('__BODY__',body))
    report=dest/'Report.html'
    report.write_text(report.read_text().replace('R5','R7').replace('R6 ·','R7 标定 ·'))
    manifest=dest/'manifest.json'
    m=json.loads(manifest.read_text())
    m['r7']={n:digest((ROOT/'app'/n).read_bytes()) for n in ('r7.py','knowledge.py','knowledge.html','inverse.py','inverse_report.py')}
    m['files']={p.name:digest(p.read_bytes()) for p in dest.iterdir() if p.is_file() and p!=manifest}
    save(manifest,m)

def landing():
    cases,_=index()
    options=[dict(key=k,label=TITLES[c['q']['platform']]+' · '+c['source']+' · '+c['cal']['vehicle']['record_id']+' / '+k[:8],q=c['q']) for k,c in cases.items() if c['cal']]
    db=dict(presets=PRESETS,titles=TITLES,options=options)
    form=(ROOT/'app/learn.html').read_text().replace('__DB__',json.dumps(db,ensure_ascii=False).replace('<','\\u003c'))
    return (ROOT/'app/knowledge.html').read_text().replace('__BODY__',form)

def serve():
    OUT.mkdir(exist_ok=True,parents=True)
    allowed={'demo'}
    lock=threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        def reply(self,code,data,kind='application/json'):
            body=data if isinstance(data,bytes) else json.dumps(data).encode()
            self.send_response(code)
            self.send_header('Content-Type',kind+'; charset=utf-8')
            self.send_header('Content-Length',str(len(body)))
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Frame-Options','DENY')
            self.end_headers()
            self.wfile.write(body)
        def do_GET(self):
            if self.headers.get('Host')!=host:return self.reply(403,{})
            if self.path=='/':return self.reply(200,landing().encode(),'text/html')
            bits=self.path.split('/')
            if len(bits)!=3 or bits[1] not in allowed or bits[2] not in ('Knowledge.html','Report.html','Drive.html','next_trials.csv','designs.csv','knowledge.json'):
                return self.reply(404,{})
            p=OUT/bits[1]/bits[2]
            if not p.is_file():return self.reply(404,{})
            self.reply(200,p.read_bytes(),{'.html':'text/html','.csv':'text/csv','.json':'application/json'}[p.suffix])
        def do_POST(self):
            if (self.path!='/learn' or self.headers.get('Host')!=host or self.headers.get('Origin')!='http://'+host
                or self.headers.get('Content-Type')!='application/json'):return self.reply(403,{})
            if not lock.acquire(False):return self.reply(409,dict(error='本机已有搜索任务'))
            try:
                n=int(self.headers.get('Content-Length',0))
                if not 0<n<=4096:raise ValueError('输入长度无效')
                req=json.loads(self.rfile.read(n))
                dest=execute(req['key'],req['request'],Path(tempfile.mkdtemp(prefix='run-',dir=OUT)))
                allowed.add(dest.name)
                self.reply(200,dict(path=dest.name))
            except (KeyError,TypeError,ValueError,OverflowError) as e:self.reply(400,dict(error=str(e)))
            except Exception as e:
                print(e,flush=True)
                self.reply(500,dict(error='计算中止，请查看本机终端'))
            finally:lock.release()
    with ThreadingHTTPServer(('127.0.0.1',0),Handler) as server:
        host='127.0.0.1:'+str(server.server_port)
        url='http://'+host+'/'
        print(url,flush=True)
        if not os.getenv('LSV_NO_BROWSER'):webbrowser.open(url)
        try:server.serve_forever()
        except KeyboardInterrupt:pass

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--demo',action='store_true')
    cli.add_argument('--request',type=Path)
    cli.add_argument('--case',default='new')
    args=cli.parse_args()
    if args.demo or args.request or args.case!='new':
        OUT.mkdir(exist_ok=True,parents=True)
        q=json.loads(args.request.read_text()) if args.request else None
        execute('demo' if args.demo else args.case,q,Path(tempfile.mkdtemp(prefix='run-',dir=OUT)),demo=args.demo)
    else:serve()
