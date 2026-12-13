"""Resume paired, full-space multi-load L1 and L2 evaluations by input hash."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
from scipy.stats import qmc
import yaml

from lsvchassis.doe.design import FACTORS, perturb_config
from lsvchassis.dynamics import VehicleConfig
from lsvchassis.metrics import ChassisPerformanceEvaluator, OBJECTIVE_NAMES, CONSTRAINT_NAMES

ROOT = Path(__file__).resolve().parents[1]
BACKEND = os.environ.get("LSV_BACKEND","numpy")
if BACKEND not in ("numpy","cpp","cuda"):
    raise ValueError("Unknown LSV_BACKEND")
OUT = ROOT / "results" / ("phase5" if BACKEND=="numpy" else f"phase5_{BACKEND}")
CFG = yaml.safe_load((ROOT/"configs/phase5.yaml").read_text())
TARGETS = [*OBJECTIVE_NAMES, *CONSTRAINT_NAMES]


def sample(n, seed):
    return qmc.Sobol(len(FACTORS), seed=seed).random_base2((n-1).bit_length())[:n]


def fingerprint(pid):
    files = [ROOT/"configs/platforms"/f"{pid}.yaml", ROOT/"src/lsvchassis/doe/design.py"]
    for module in ["metrics", "dynamics"]:
        files.extend(sorted((ROOT/"src/lsvchassis"/module).glob("*.py")))
    if BACKEND!="numpy":
        acc = ROOT/"src/lsvchassis/accelerated"
        files.extend([acc/"batch.py", acc/"solver.cu"])
    return hashlib.sha256(b"".join(p.read_bytes() for p in files)).hexdigest()


def evaluate(job):
    pid, key, x, version, seed = job
    file = OUT/"cache"/f"{key}.json"
    if not file.exists():
        base = VehicleConfig.from_yaml(ROOT/"configs/platforms"/f"{pid}.yaml")
        cfg = perturb_config(base, x)
        ev = ChassisPerformanceEvaluator.for_config(cfg)
        data = dict(platform=pid, x=x.tolist(), version=version, seed=seed, targets=TARGETS)
        for tag, fn in [("SIM-L1", lambda:ev.evaluate_l1(cfg)), ("SIM-L2", lambda:ev.evaluate_l2(cfg, seed=seed))]:
            start = time.perf_counter()
            report = fn()
            assert report.provenance.value == tag
            data[tag] = [*report.objectives, *report.constraints]
            data[tag+"_s"] = time.perf_counter()-start
        tmp = file.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, allow_nan=False))
        tmp.replace(file)
    return key


def plan(mode):
    spec = CFG[mode]
    versions = {p:fingerprint(p) for p in CFG["platforms"]}
    road = CFG["road_seed"]
    rows, jobs = [], {}
    for split, seeds, n in [("test",[CFG["test_seed"]],spec["test"]),("train",spec["seeds"],max(spec["sizes"]))]:
        for seed in seeds:
            for i, x in enumerate(sample(n, seed)):
                for pid, version in versions.items():
                    key = hashlib.sha256(f"{pid}:{version}:{road}".encode()+x.tobytes()).hexdigest()
                    if key in jobs:
                        raise ValueError("Duplicate design across splits")
                    jobs[key] = (pid,key,x,version,road)
                    rows.append(dict(platform=pid, split=split, seed=seed, row=i, key=key))
    return rows, jobs


def evaluate_fast(jobs, pool, size):
    from lsvchassis.accelerated.batch import evaluate_batch
    for pid in CFG["platforms"]:
        base = VehicleConfig.from_yaml(ROOT/"configs/platforms"/f"{pid}.yaml")
        ev = ChassisPerformanceEvaluator.for_config(base)
        pending = [j for j in jobs.values() if j[0]==pid and not (OUT/"cache"/f"{j[1]}.json").exists()]
        for offset in range(0,len(pending),size):
            chunk = pending[offset:offset+size]
            configs = [perturb_config(base,j[2]) for j in chunk]
            start = time.perf_counter()
            high = evaluate_batch(configs,CFG["road_seed"],BACKEND,pool)
            average = (time.perf_counter()-start)/len(chunk)
            for (_,key,x,version,seed),cfg,report in zip(chunk,configs,high,strict=True):
                start = time.perf_counter()
                low = ev.evaluate_l1(cfg)
                data = dict(platform=pid,x=x.tolist(),version=version,seed=seed,targets=TARGETS,
                            backend=BACKEND,turn="numpy" if pid=="sightseeing" else BACKEND,
                            **{"SIM-L1":[*low.objectives,*low.constraints],"SIM-L1_s":time.perf_counter()-start,
                               "SIM-L2":[*report.objectives,*report.constraints],"SIM-L2_s":average})
                file = OUT/"cache"/f"{key}.json"
                tmp = file.with_suffix(".tmp")
                tmp.write_text(json.dumps(data,allow_nan=False))
                tmp.replace(file)
            print(pid,offset+len(chunk),"/",len(pending),flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["pilot","full"], default="pilot")
    parser.add_argument("--batch",type=int,default=64)
    args = parser.parse_args()
    if args.batch<1:
        parser.error("Positive batch size required")
    mode = args.mode
    (OUT/"cache").mkdir(parents=True, exist_ok=True)
    rows, jobs = plan(mode)
    with ProcessPoolExecutor(CFG["workers"],mp_context=mp.get_context("spawn")) as pool:
        if BACKEND!="numpy":
            evaluate_fast(jobs,pool,args.batch)
        else:
            for i,_ in enumerate(pool.map(evaluate,jobs.values()),1):
                if i % 8 == 0:
                    print(i, "/", len(rows), flush=True)
    (OUT/f"{mode}.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
