"""Independent road realizations on frozen R1 Pareto candidates."""
import json, hashlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from experiments.report import ROOT
from lsvchassis.optim.search import front
from lsvchassis.dynamics import VehicleConfig
from lsvchassis.doe.design import perturb_config
from lsvchassis.accelerated.batch import evaluate_batch
from lsvchassis.metrics import OBJECTIVE_NAMES,CONSTRAINT_NAMES

study=ROOT/'results/study'
out=ROOT/'results/roads'
seeds=[701,702,703,704]
sha=lambda b:hashlib.sha256(b).hexdigest()
def frozen():
    manifest=json.loads((study/'manifest.json').read_text())
    raw=(study/'trials.json').read_bytes()
    files=sorted([*ROOT.glob('src/**/*.py'),*ROOT.glob('src/**/*.cu'),*ROOT.glob('configs/platforms/*.yaml')])
    source=sha(b''.join(f.read_bytes() for f in files)+str(manifest['config']['road_seed']).encode())
    if source!=manifest['source'] or sha(raw)!=manifest['trials']:
        raise ValueError('Study or simulator changed, rebuild first')
    return manifest,json.loads(raw)

def run():
    m,runs=frozen()
    cache=out/m['source']
    cache.mkdir(exist_ok=True,parents=True)
    records=[]
    with ProcessPoolExecutor(2) as pool:
        for pid in m['config']['platforms']:
            base=VehicleConfig.from_yaml(ROOT/f'configs/platforms/{pid}.yaml')
            designs={tuple(x):y for r in runs if r['platform']==pid for x,y in zip(r['x'],r['y'],strict=True)}
            ids=front(np.array(list(designs.values())))
            xs=np.array(list(designs))[ids]
            keys=[sha(x.tobytes())[:12] for x in xs]
            for seed in [m['config']['road_seed'],*seeds]:
                if seed in seeds:
                    todo=[i for i,k in enumerate(keys) if not (cache/f'{pid}-{k}-{seed}.json').exists()]
                    for start in range(0,len(todo),12):
                        subset=todo[start:start+12]
                        reports=evaluate_batch([perturb_config(base,xs[i]) for i in subset],seed,'cpp',pool)
                        for i,r in zip(subset,reports,strict=True):
                            p=cache/f'{pid}-{keys[i]}-{seed}.json'
                            tmp=p.with_suffix('.tmp')
                            tmp.write_text(json.dumps([*r.objectives,*r.constraints],allow_nan=False))
                            tmp.replace(p)
                for x,key in zip(xs,keys):
                    y=json.loads((cache/f'{pid}-{key}-{seed}.json').read_text()) if seed in seeds else designs[tuple(x)]
                    if len(y)!=15 or not np.isfinite(y).all():raise ValueError(key)
                    records.append(dict(platform=pid,design=key,road=seed,passed=max(y[6:])<=1e-9,
                        **dict(zip((*OBJECTIVE_NAMES,*CONSTRAINT_NAMES),y))))
                print(pid,seed,len(xs),flush=True)
    pd.DataFrame(records).to_csv(out/'roads.csv',index=False)
    (out/'manifest.json').write_text(json.dumps(dict(source=m['source'],trials=m['trials'],seeds=seeds,
        baseline=m['config']['road_seed'],provenance='SIM-L2',scope='R1 front only',hash=sha((out/'roads.csv').read_bytes())),indent=2))

if __name__=='__main__':run()
