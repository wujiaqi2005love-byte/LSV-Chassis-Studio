"""Compare all 15 outputs against the archived NumPy pilot without modifying it."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import json
import time
import numpy as np
import pandas as pd
from phase5_data import ROOT, TARGETS, CFG
from lsvchassis.doe.design import FACTORS, perturb_config
from lsvchassis.accelerated.batch import evaluate_batch
from lsvchassis.dynamics import VehicleConfig


def check(backend, pool):
    data = pd.read_parquet(ROOT/"results/phase5/pilot/paired.parquet")
    summary = dict(backend=backend,reference="SIM-L2",platforms={})
    if backend=="cuda":
        import cupy as cp
        summary["device"] = str(cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"])
        summary["runtime"] = cp.cuda.runtime.runtimeGetVersion()
    for pid in CFG["platforms"]:
        df = data[data.platform==pid]
        if len(df)!=32 or df.key.nunique()!=32:
            raise ValueError("Expected 32 unique reference designs per platform")
        base = VehicleConfig.from_yaml(ROOT/"configs/platforms"/f"{pid}.yaml")
        configs = [perturb_config(base,u) for u in df[list(FACTORS)].to_numpy()]
        start = time.perf_counter()
        reports = evaluate_batch(configs,CFG["road_seed"],backend,pool)
        seconds = time.perf_counter()-start
        got = np.array([[*r.objectives,*r.constraints] for r in reports])
        ref = df[["SIM-L2_"+k for k in TARGETS]].to_numpy()
        flips = int(((got[:,6:]<=1e-9)!=(ref[:,6:]<=1e-9)).sum())
        err = abs(got-ref).max(axis=0)
        print(pid,seconds,flips,err,flush=True)
        summary["platforms"][pid] = dict(seconds=seconds, designs=len(df),flips=flips,
            max_abs=dict(zip(TARGETS,err)),passed=bool(not flips and np.allclose(got,ref,rtol=1e-6,atol=1e-7)))
    dest = ROOT/f"results/phase5_{backend}"
    dest.mkdir(exist_ok=True,parents=True)
    (dest/"validation.json").write_text(json.dumps(summary,indent=2))
    if not all(p["passed"] for p in summary["platforms"].values()):
        raise RuntimeError("Numerical check failed")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend",choices=["cpp","cuda"],default="cuda")
    with ProcessPoolExecutor(CFG["workers"],mp_context=mp.get_context("spawn")) as pool:
        check(parser.parse_args().backend,pool)
