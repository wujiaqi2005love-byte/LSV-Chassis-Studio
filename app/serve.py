"""Single-user, loopback-only design review. One simulation at a time."""
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer
import json, hashlib, webbrowser, os, sys, tempfile
import numpy as np
from lsvchassis.doe.design import perturb_config

from lsvchassis.dynamics import VehicleConfig
from lsvchassis.metrics.scenarios import SCENARIO_PROFILES
from lsvchassis.accelerated.batch import evaluate_batch
from experiments.report import ROOT,settings

OUT=ROOT/'results/study'

def workbench():
    upgraded=OUT/'Chassis-R2.html'
    return upgraded if upgraded.exists() and upgraded.stat().st_mtime_ns>=(OUT/'Chassis.html').stat().st_mtime_ns else OUT/'Chassis.html'

def evaluate(req):
    pid=req['platform']
    if pid not in SCENARIO_PROFILES: raise ValueError('Unknown platform')
    x=np.asarray(req['x'],dtype=float)
    base=VehicleConfig.from_yaml(ROOT/f'configs/platforms/{pid}.yaml')
    car=perturb_config(base,x)
    manifest=json.loads((OUT/'manifest.json').read_text())
    files=sorted([*ROOT.glob('src/**/*.py'),*ROOT.glob('src/**/*.cu'),*ROOT.glob('configs/platforms/*.yaml')])
    seed=manifest['config']['road_seed']
    sha=hashlib.sha256(b''.join(f.read_bytes() for f in files)+str(seed).encode()).hexdigest()
    if sha!=manifest['source'] or req['source']!=sha: raise ValueError('Rebuild study after model changes')
    roads=[]
    for k in [seed,701,702,703,704]:
        simulation=evaluate_batch([car],k,'cpp')[0]
        if k==seed:report=simulation
        values=[*simulation.objectives,*simulation.constraints]
        if not np.isfinite(values).all():raise ValueError('Invalid simulation')
        roads.append(dict(seed=k,ride=values[0],load=values[2],g=list(simulation.constraints)))
    return dict(id=hashlib.sha256(x.tobytes()).hexdigest()[:12],x=x.tolist(),parts=settings(car),
        roads=roads,allPass=all(max(t['g'])<=1e-9 for t in roads),
        bias=car.brake_bias_front,methods=['手动复算'],y=[*report.objectives,*report.constraints])

class Review(BaseHTTPRequestHandler):
    def send(self,status,data,mime='application/json'):
        self.send_response(status)
        self.send_header('Content-Type',mime+'; charset=utf-8')
        self.send_header('X-Frame-Options','DENY')
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(data)))
        self.end_headers()
        self.wfile.write(data)
    def do_GET(self):
        if self.path!='/' or self.headers.get('Host')!=self.server.host:
            return self.send(404,b'{}')
        self.send(200,(workbench()).read_bytes(),'text/html')
    def do_POST(self):
        if (self.path!='/evaluate' or self.headers.get('Host')!=self.server.host or
            self.headers.get('Origin')!='http://'+self.server.host or
            self.headers.get('Content-Type')!='application/json'):
            return self.send(403,b'{}')
        try:
            length=int(self.headers.get('Content-Length','0'))
            if not 0<length<=4096: raise ValueError()
            req=json.loads(self.rfile.read(length))
            result=evaluate(req)
            payload=json.dumps(result,allow_nan=False).encode()
        except (KeyError,TypeError,ValueError,OverflowError):
            return self.send(400,b'{}')
        except Exception as err:
            print(err,flush=True)
            return self.send(500,b'{}')
        self.send(200,payload)

def offline(path):
    req=json.loads(Path(path).read_text())
    original=evaluate(dict(req,x=req['original']))
    current=evaluate(req)
    script='load('+json.dumps(req['platform'])+');pin='+json.dumps(original,allow_nan=False)+';select('+json.dumps(current,allow_nan=False)+');'
    html=(workbench()).read_text().replace('/*REVIEW*/',script)
    with tempfile.NamedTemporaryFile(mode='w',suffix='.html',prefix='Review-',dir=OUT,delete=False) as f:
        f.write(html)
    return Path(f.name)

def launch(path):
    print(path,flush=True)
    if not os.environ.get('LSV_NO_BROWSER'): webbrowser.open(path.as_uri())

if __name__=='__main__':
    if len(sys.argv)>1:
        launch(offline(sys.argv[1]))
    else:
        try:
            server=HTTPServer(('127.0.0.1',0),Review)
        except OSError:
            launch(workbench())
        else:
            with server:
                server.host='127.0.0.1:'+str(server.server_port)
                url='http://'+server.host+'/'
                print(url,flush=True)
                if not os.environ.get('LSV_NO_BROWSER'): webbrowser.open(url)
                try: server.serve_forever()
                except KeyboardInterrupt: pass
