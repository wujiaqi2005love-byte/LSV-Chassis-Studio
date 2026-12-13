"""Evaluate held-out paired L2 predictions. Never use test labels for calibration."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score
from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import xgboost

from phase5_data import CFG, OUT, ROOT, TARGETS, plan
from lsvchassis.doe.design import FACTORS
from lsvchassis.surrogates.models import METHODS, CHEAP_INPUT, Emulator, calibrate, metrics, classification


def load(mode):
    rows, jobs = plan(mode)
    if json.loads((OUT/f"{mode}.json").read_text()) != rows:
        raise ValueError("Stale cache index. Run phase5_data.py again.")
    data = []
    for row in rows:
        pid,key,x,version,seed = jobs[row["key"]]
        item = json.loads((OUT/"cache"/f"{key}.json").read_text())
        if (item["platform"],item["version"],item["seed"],item["targets"],item["x"]) != (
                pid,version,seed,TARGETS,x.tolist()):
            raise ValueError(key)
        point = {**row, **dict(zip(FACTORS,x))}
        for tag in ("SIM-L1","SIM-L2"):
            values = item[tag]
            if len(values)!=len(TARGETS) or not np.isfinite(values).all():
                raise ValueError(key)
            point.update({tag+"_"+k:v for k,v in zip(TARGETS,values)})
            point[tag+"_s"] = item[tag+"_s"]
        data.append(point)
    return pd.DataFrame(data)


def arrays(df):
    return (df[list(FACTORS)].to_numpy(), *[df[[tag+"_"+k for k in TARGETS]].to_numpy()
                                           for tag in ("SIM-L1","SIM-L2")])


def benchmark(train, test, meta, folder):
    x,l,y = arrays(train)
    u,b,t = arrays(test)
    scores, decisions, preds = [], [], []
    for name in METHODS:
        info = dict(**meta, method=name)
        start = time.perf_counter()
        sigma = calibrate(name,meta["seed"],x,l,y)
        model = Emulator(name,meta["seed"]).fit(x,l,y)
        fit = time.perf_counter()-start
        start = time.perf_counter()
        mean,_ = model.predict(u,b)
        infer = (time.perf_counter()-start)/len(test)
        cheap = test["SIM-L1_s"].mean() if name in CHEAP_INPUT else 0.
        decisions.append(dict(**info,**classification(t,mean),fit_s=fit,predict_s=infer,
                              with_l1_s=infer+cheap))
        result = metrics(t,mean,sigma)
        for j,k in enumerate(TARGETS):
            scores.append(dict(**info,target=k,**{m:v[j] for m,v in result.items()}))
        preds.append(pd.DataFrame(mean,columns=TARGETS).assign(key=test.key.to_numpy(),**info))
        if meta["seed"] == CFG[folder.name]["seeds"][0] and meta["n"] == CFG[folder.name]["sizes"][0]:
            joblib.dump(dict(model=model,sigma=sigma,targets=TARGETS,factors=FACTORS,**info),
                        folder/f"{meta['platform']}_{name}.joblib",compress=3)
    return scores, decisions, pd.concat(preds)


def transfer(train, test, pid, seed, n):
    source = train[train.platform!=pid]
    target = train[train.platform==pid]
    u,b,t = arrays(test)
    for count in [0,10,20,50]:
        if count>n:
            continue
        adapt = target.iloc[:count]
        for name,frame in [("pooled",pd.concat([source,adapt])),("scratch",adapt)]:
            if not len(frame):
                mean = b
                name = "L1"
            else:
                x,l,y = arrays(frame)
                # Nonlinear feature transfer of L2 corrections, using L1 for platform context.
                model = Emulator("RF",seed).fit(np.c_[x,l],l,y-l)
                mean = b+model.predict(np.c_[u,b],b)[0]
            for k,v in zip(TARGETS,np.sqrt(np.mean((t-mean)**2,0))):
                yield dict(platform=pid,seed=seed,n=n,new=count,method=name,target=k,rmse=v)


def ood(train, test, pid, seed, n):
    x,l,y = arrays(train)
    z = np.c_[x,l]
    norm = StandardScaler().fit(z)
    cov = LedoitWolf().fit(norm.transform(z))
    gp = Emulator("GP",seed).fit(z,l,y)
    mlp = Emulator("MLP5",seed).fit(z,l,y)
    u,b,_ = arrays(test[test.platform==pid])
    a = np.c_[u,b]
    # Convex combinations versus points beyond the observed maximum on one coordinate.
    rng = np.random.default_rng(seed)
    inside = rng.dirichlet(np.full(n,2/n),size=len(a)) @ z
    outside = inside.copy()
    outside[:,0] = 1.
    other,lo,_ = arrays(test[test.platform!=pid])
    for task,neg,pos in [("hull_stress",inside,outside),("unseen",a,np.c_[other,lo])]:
        points = np.vstack([neg,pos])
        labels = np.r_[np.zeros(len(neg)),np.ones(len(pos))]
        for name,score in [("Mahalanobis",cov.mahalanobis(norm.transform(points))),
                           ("GP",gp.predict(points,np.zeros((len(points),len(TARGETS))))[1][:,0]),
                           ("MLP5",mlp.predict(points,np.zeros((len(points),len(TARGETS))))[1][:,0])]:
            yield dict(platform=pid,seed=seed,n=n,method=name,task=task,auroc=roc_auc_score(labels,score))


def main(mode):
    folder = OUT/mode
    folder.mkdir(exist_ok=True)
    data = load(mode)
    data.to_parquet(folder/"paired.parquet",index=False)
    spec = CFG[mode]
    test = data[data.split=="test"]
    files = [ROOT/"configs/phase5.yaml", Path(__file__).resolve(), ROOT/"scripts/phase5_data.py",
             ROOT/"src/lsvchassis/surrogates/models.py",OUT/f"{mode}.json"]
    manifest = dict(config=CFG, mode=mode, provenance=["SIM-L1","SIM-L2"], python=platform.python_version(),
                    versions={m.__name__:m.__version__ for m in [np,scipy,sklearn,xgboost,pd]},
                    sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    tables = {k:[] for k in ["metrics","decisions","transfer","ood"]}
    counts = Counter()
    for seed in spec["seeds"]:
        for n in spec["sizes"]:
            train = data[(data.split=="train") & (data.seed==seed) & (data.row<n)]
            for pid in CFG["platforms"]:
                a = train[train.platform==pid]
                b = test[test.platform==pid]
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always",ConvergenceWarning)
                    scores,dec,preds = benchmark(a,b,dict(platform=pid,n=n,seed=seed),folder)
                    tables["metrics"].extend(scores)
                    tables["decisions"].extend(dec)
                    tables["transfer"].extend(transfer(train,b,pid,seed,n))
                    tables["ood"].extend(ood(a,test,pid,seed,n))
                    counts.update(w.category.__name__ for w in caught)
                preds.to_parquet(folder/f"pred_{pid}_{seed}_{n}.parquet",index=False)
                print(pid,seed,n,dict(counts),flush=True)
            for key,rows in tables.items():
                pd.DataFrame(rows).assign(reference="SIM-L2").to_csv(folder/f"{key}.csv",index=False)
    manifest["warnings"] = dict(counts)
    (folder/"manifest.json").write_text(json.dumps(manifest,indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode",choices=["pilot","full"],default="pilot")
    with threadpool_limits(1):
        main(parser.parse_args().mode)
