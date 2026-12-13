"""Local R6 upload and batch workflow."""
import argparse,json,os,tempfile,threading,webbrowser
from pathlib import Path
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import yaml
from app.inverse import ROOT,parse,search,digest
from app.inverse_report import output,picked,table
from app.twin import FILES,CHANNELS,calibrate
from app.intake import build

OUT=ROOT/'results/twin'
DEMO=ROOT/'twin/example'
LIMIT=32*1024*1024

def save(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2))

def execute(folder,goals,dest):
    if set(goals)!={'road','speed','comfort','budget'}:raise ValueError('请填写四项目标')
    if sum((folder/f).stat().st_size for f in FILES)>LIMIT:raise ValueError('文件合计超过 32 MiB')
    base,_,v=build(folder)
    q,_,_=parse(dict(goals,platform=v['platform'],mass=base.curb_mass,payload=base.max_payload_mass))
    car,d,traces=calibrate(folder)
    dest.mkdir(parents=True,exist_ok=True)
    if any(dest.iterdir()):raise ValueError('结果目录必须为空')
    d.update(request=q,inputs={f:digest((folder/f).read_bytes()) for f in FILES})
    margin=max(0,d['bias'])
    if margin>=q['comfort']:d['issues'].append('偏差余量超过舒适性上限')
    d['margin']=margin
    save(dest/'calibration.json',d)
    result=None
    if not d['issues']:
        path=dest/'calibrated.yaml'
        path.write_text(yaml.safe_dump(json.loads(json.dumps(asdict(car))),sort_keys=False,allow_unicode=True))
        pressure=[d['bench'][a]['tested_bar'] for a in ('front','rear')]
        result=search(dict(q,comfort=q['comfort']-margin),twin=car,pressure=pressure)
        result['twin']=dict(target=q['comfort'],margin=margin,source=v['source'],bias=d['bias'],pressure=pressure)
        for r in [result['baseline'],*result['records']]:
            r['corrected_wk']=max(0.,r['ride']+d['bias'])
        save(dest/'result.json',result)
        output(result,dest,twin=car)
        print('R6',result['selected'],flush=True)
    finish(dest,d,traces,result)
    return dest

def finish(dest,d,traces,result):
    from app.inverse_report import LABELS
    v=d['vehicle']
    fit=d['fit']
    q=d['request']
    test=[r for r in d['runs'] if r['split']=='test']
    def avg(i):return sum(abs(r['wk'][i]-r['wk'][0]) for r in test)/len(test)
    source='合成样例 · 未经实车验证' if v['source']=='DEMO' else '用户采集 · 来源未核验'
    status='停止搜索' if d['issues'] else '验证通过 · 已重新搜索'
    summary=f"""<p>{source}　/　{v['platform']}　/　{v['record_id']}</p>
    <h1>车辆数字孪生 <em>{status}</em></h1>
    <p>{q['mass']:g} kg 整备　+ {q['payload']:g} kg 载重　·　{q['speed']:g} km/h　·　{q['road']} 级路面　·　Wk ≤ {q['comfort']:g} m/s²　·　预算 {q['budget']:g} USD</p>
    <div class="cards"><div>独立验证 / 全部试车<b>{len(test)} / {len(d['runs'])} 段</b></div>
    <div>验证 Wk 平均绝对误差 · m/s²<b>{avg(1):.4f} → {avg(3):.4f}</b></div>
    <div>训练集 Wk 修正量 · m/s²<b>{d['bias']:+.4f}</b></div></div>"""
    if d['issues']:summary+='<aside>'+' · '.join(d['issues'])+'。请复核输入与模型，未生成新候选。</aside>'
    def change(r,i):return ' → '.join(f'{x[i]:.4f}' for x in r['rmse'])
    summary+='<h2>01　逐段验证</h2><p>时域均方根误差依次显示初始值和标定值。Wk 按座椅加权加速度计算，验证段未参与拟合。</p>'
    summary+=table(['试车','分组','km/h','载荷','加速度 m/s²','四轮位移 mm','四轮轮载 N','Wk 采集 / 初始 / 标定 / 修正'],
        [[r['run'],'验证' if r['split']=='test' else '拟合',r['kmh'],f"{r['load']:.0%}",*[change(r,i) for i in range(3)],' / '.join(f'{w:.4f}' for w in r['wk'])] for r in d['runs']])
    summary+='<div id="plot"></div><h2>02　物理参数识别</h2>'
    summary+=table(['参数','前轴倍率','后轴倍率'],[[name,*[f'{z:.5f}' for z in fit['scales'][i:i+2]]] for i,name in zip([0,2,4],['弹簧线性刚度','台架压缩与回弹阻尼','轮胎垂向刚度'])])
    summary+=f"<p>求解器评估 {fit['steps']} 次　·　雅可比条件数 {fit['condition'] or '不可辨识'}　·　座椅相对重心 x / y 为 {d['seat_xy_m']} m</p>"
    summary+=table(['轴','压缩 RMSE N','回弹 RMSE N','轮胎 RMSE N/mm','试验气压 bar'],[[a,f"{z['comp']['rmse_N']:.4f}",f"{z['reb']['rmse_N']:.4f}",f"{z['tire_rmse_N_mm']:.4f}",' – '.join(map(str,z['tested_bar']))] for a,z in d['bench'].items()])
    if result:
        rs=picked(result)
        summary+=f"""<h2>03　标定后逆向设计</h2><p>初筛 {len(result['records'])} 个设计，{sum(r['complete'] for r in result['records'])} 个完成五路面复核，{sum(r['ok'] for r in result['records'])} 个达标，展示 {len(rs)-1} 个代表方案。以原始与修正 Wk 中较大值筛选，九项物理约束保持原判。</p>"""
        summary+=table(['方案','编号','最差 Wk','修正 Wk','成本 USD','冲击 m/s²','未通过项'],[[r['role'] or '标定基型',r['id'],f"{r['ride']:.4f}",f"{r['corrected_wk']:.4f}",f"{r['cost']:.2f}",f"{r['peak']:.3f}",'、'.join(r['fail']) or '无'] for r in rs])
        summary+='<p>各方案前轴 / 后轴参数，轮胎尺寸锁定，胎压限制在试验区间内。</p>'
        summary+=table(['设计参数']+[r['id'] for r in rs],[[LABELS[i],*[f"{r['parts'][0][i]:.3f} / {r['parts'][1][i]:.3f}" for r in rs]] for i in [0,1,2,4,6,10,11,12]])
    summary+='<aside>仅用于模型评审。惯量、载荷分布、制动、成本等仍含假设。修正量跨道路和改型的适用性尚未验证。候选需另做台架和整车试验。</aside>'
    payload=dict(channels=CHANNELS,traces=traces,initial=next(i for i,r in enumerate(d['runs']) if r['split']=='test'))
    html=(ROOT/'app/twin.html').read_text().replace('__DATA__',json.dumps(payload,separators=(',',':'),allow_nan=False)).replace('__SUMMARY__',summary)
    (dest/'Twin.html').write_text(html)
    files={f.name:digest(f.read_bytes()) for f in dest.iterdir() if f.is_file() and f.name!='manifest.json'}
    manifest=dest/'manifest.json'
    m=json.loads(manifest.read_text()) if manifest.exists() else {}
    m.update(files=files,inputs=d['inputs'],r6={n:digest((ROOT/'app'/n).read_bytes()) for n in ('twin.py','r6.py','intake.py','twin.html')})
    save(manifest,m)

def upload(data):
    files=data['files']
    if not isinstance(files,dict) or set(files)!=set(FILES) or not all(isinstance(v,str) for v in files.values()):
        raise ValueError('请一次选择模板中的六份 CSV')
    with tempfile.TemporaryDirectory() as tmp:
        for n in FILES:(Path(tmp)/n).write_text(files[n],encoding='utf-8')
        return execute(Path(tmp),data['goals'],Path(tempfile.mkdtemp(prefix='run-',dir=OUT)))

def serve():
    OUT.mkdir(exist_ok=True,parents=True)
    allowed={'demo'}
    lock=threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        def reply(self,code,data,mime='application/json'):
            body=data if isinstance(data,bytes) else json.dumps(data).encode()
            self.send_response(code)
            self.send_header('Content-Type',mime+'; charset=utf-8')
            self.send_header('Content-Length',str(len(body)))
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Frame-Options','DENY')
            self.end_headers()
            self.wfile.write(body)
        def do_GET(self):
            if self.headers.get('Host')!=host:return self.reply(403,{})
            if self.path=='/':return self.reply(200,(ROOT/'app/upload.html').read_bytes(),'text/html')
            bits=self.path.split('/')
            if len(bits)!=3 or bits[1] not in allowed or bits[2] not in ('Twin.html','Drive.html','Report.html','designs.csv','calibration.json','calibrated.yaml'):
                return self.reply(404,{})
            f=OUT/bits[1]/bits[2]
            if not f.is_file():return self.reply(404,{})
            self.reply(200,f.read_bytes(),{'.html':'text/html','.csv':'text/csv','.yaml':'application/yaml'}.get(f.suffix,'application/json'))
        def do_POST(self):
            if (self.path!='/fit' or self.headers.get('Host')!=host or self.headers.get('Origin')!='http://'+host
                or self.headers.get('Content-Type')!='application/json'):return self.reply(403,{})
            if not lock.acquire(False):return self.reply(409,dict(error='本机正在标定'))
            try:
                length=int(self.headers.get('Content-Length',0))
                if not 0<length<=LIMIT*2:raise ValueError('上传长度无效')
                folder=upload(json.loads(self.rfile.read(length)))
                allowed.add(folder.name)
                print(folder,flush=True)
                self.reply(200,dict(path=folder.name,verified=(folder/'result.json').exists()))
            except (TypeError,ValueError,KeyError,OverflowError) as e:self.reply(400,dict(error=str(e)))
            except Exception as e:
                print(e,flush=True)
                self.reply(500,dict(error='计算中止，请检查终端与输入量纲'))
            finally:lock.release()
    with ThreadingHTTPServer(('127.0.0.1',0),Handler) as server:
        host='127.0.0.1:'+str(server.server_port)
        print('http://'+host+'/',flush=True)
        if not os.getenv('LSV_NO_BROWSER'):webbrowser.open('http://'+host+'/')
        try:server.serve_forever()
        except KeyboardInterrupt:pass

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('folder',nargs='?',type=Path)
    cli.add_argument('--goals',type=Path)
    cli.add_argument('--demo',action='store_true')
    args=cli.parse_args()
    if args.demo or args.folder:
        OUT.mkdir(exist_ok=True,parents=True)
        if args.demo:
            if args.folder or args.goals:cli.error('--demo 仅运行内置样例')
            folder=DEMO
            goals=dict(road='C',speed=19.2,comfort=.75,budget=1050)
        else:
            if not args.goals:cli.error('需要 --goals 目标 JSON')
            folder=args.folder
            goals=json.loads(args.goals.read_text(encoding='utf-8-sig'))
        dest=execute(folder,goals,Path(tempfile.mkdtemp(prefix='run-',dir=OUT)))
        print(dest/'Twin.html')
    else:serve()
