"""Launch R5 locally or run a single input JSON without any web server."""
import os,sys,webbrowser,tempfile,threading,time
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import argparse,json,base64,gzip
from app.inverse import parse,snapshot,PRESETS,TITLES,ROOT
from app.inverse_report import output,OUT,LABELS,CONSTRAINTS

def render(results,server=False):
    template=(ROOT/'app/inverse.html').read_text()
    payload=dict(presets=PRESETS,titles=TITLES,labels=LABELS,limits=CONSTRAINTS,server=server,results=results)
    return template.replace('__CASES__',json.dumps(payload,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<','\\u003c'))

def entry_for(folder,result):
    packed=gzip.compress((folder/'Drive.html').read_bytes(),compresslevel=5,mtime=0)
    return dict(data=result,report=(folder/'Report.html').read_text(),
        csv=(folder/'designs.csv').read_text(),drive=base64.b64encode(packed).decode())

def demo(server=False):
    results={}
    for pid in PRESETS:
        folder=OUT/pid
        result=json.loads((folder/'result.json').read_text())
        results[pid]=entry_for(folder,result)
    return render(results,server)

def execute(req,folder=None):
    req,_,_=parse(req)
    OUT.mkdir(exist_ok=True,parents=True)
    dest=folder or Path(tempfile.mkdtemp(prefix='run-',dir=OUT))
    d=snapshot(req,dest)
    output(d,dest)
    entry=entry_for(dest,d)
    (dest/'Inverse.html').write_text(render({req['platform']:entry}))
    print('已生成',dest,flush=True)
    return dest,entry

def open_result(path):
    print(path,flush=True)
    if not os.getenv('LSV_NO_BROWSER'):webbrowser.open(path.as_uri())

def wizard():
    keys=list(PRESETS)
    print('   '.join(f'{j+1} {TITLES[k]}' for j,k in enumerate(keys)))
    s=input('基型编号 [1] ').strip() or '1'
    if s not in ('1','2','3','4'):raise ValueError('请输入 1 到 4')
    q=PRESETS[keys[int(s)-1]].copy()
    for name,label in zip(('mass','payload','speed','road','comfort','budget'),
        ('整备质量 kg','最大载重 kg','巡航速度 km/h','随机路面等级 B/C/D/E','最差座椅 Wk RMS 上限 m/s²','底盘物料预算 USD')):
        value=input(f'{label} [{q[name]}] ').strip()
        if value:q[name]=value.upper() if name=='road' else float(value)
    return q

def serve():
    lock=threading.Lock()
    allowed=set(PRESETS)
    class Handler(BaseHTTPRequestHandler):
        def reply(self,code,b,kind='application/json'):
            if isinstance(b,dict):b=json.dumps(b,ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header('Content-Type',kind+'; charset=utf-8')
            self.send_header('X-Frame-Options','DENY')
            self.send_header('Content-Length',str(len(b)))
            self.send_header('Cache-Control','no-store')
            self.end_headers()
            self.wfile.write(b)
        def do_GET(self):
            if self.headers.get('Host')!=host:return self.reply(403,{})
            if self.path=='/':return self.reply(200,demo(True).encode(),'text/html')
            bits=self.path.split('/')
            if len(bits)!=3 or bits[1] not in allowed or bits[2] not in ('Drive.html','designs.csv','Report.html'):
                return self.reply(404,{})
            p=OUT/bits[1]/bits[2]
            return self.reply(200,p.read_bytes(),'text/csv' if p.suffix=='.csv' else 'text/html')
        def do_POST(self):
            if (self.path!='/search' or self.headers.get('Host')!=host or self.headers.get('Origin')!='http://'+host
                or self.headers.get('Content-Type')!='application/json'):return self.reply(403,{})
            if not lock.acquire(blocking=False):return self.reply(409,dict(error='本机已有搜索任务运行'))
            try:
                length=int(self.headers.get('Content-Length','0'))
                if not 0<length<=2048:raise ValueError('输入长度不正确')
                folder,entry=execute(json.loads(self.rfile.read(length)))
                allowed.add(folder.name)
                entry['path']=folder.name+'/'
                return self.reply(200,entry)
            except (TypeError,ValueError,KeyError) as e:return self.reply(400,dict(error=str(e)))
            except Exception as e:
                print(e,flush=True)
                return self.reply(500,dict(error='仿真未完成，请检查终端日志'))
            finally:lock.release()
    try:server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    except OSError:
        print('当前不支持本机端口，使用交互输入。按回车采用示例值。')
        return open_result(execute(wizard())[0]/'Inverse.html')
    with server:
        host='127.0.0.1:'+str(server.server_port)
        print('http://'+host+'/',flush=True)
        if not os.getenv('LSV_NO_BROWSER'):webbrowser.open('http://'+host+'/')
        try:server.serve_forever()
        except KeyboardInterrupt:pass

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    group=cli.add_mutually_exclusive_group()
    group.add_argument('--request',type=Path)
    group.add_argument('--prompt',action='store_true')
    group.add_argument('--demo',action='store_true')
    group.add_argument('--rebuild',action='store_true')
    args=cli.parse_args()
    if args.rebuild:
        for pid in PRESETS:execute(PRESETS[pid],OUT/pid)
        (OUT/'Inverse.html').write_text(demo())
    elif args.demo:(OUT/'Inverse.html').write_text(demo())
    elif args.request or args.prompt:
        req=wizard() if args.prompt else json.loads(args.request.read_text(encoding='utf-8-sig'))
        open_result(execute(req)[0]/'Inverse.html')
    else:serve()
