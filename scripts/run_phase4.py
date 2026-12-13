"""Run a four-platform L1 pilot. Each worker owns one platform."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import platform
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pyarrow
import scipy
from scipy.spatial.distance import pdist
from scipy.stats import qmc
import yaml

from lsvchassis.data.simulation import OUTPUTS, VERSION, validate
from lsvchassis.doe.design import FACTORS, perturb_config
from lsvchassis.doe.sensitivity import designs, effects, indices, intervals, morris, paired_design
from lsvchassis.dynamics import VehicleConfig
from lsvchassis.metrics import ChassisPerformanceEvaluator, CONSTRAINT_NAMES

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/phase4.yaml"
OUT = ROOT / "results/phase4"


def run(job):
    pid, seed, cfg = job
    base = VehicleConfig.from_yaml(ROOT / "configs/platforms" / f"{pid}.yaml")
    evaluator = ChassisPerformanceEvaluator.for_config(base)
    records = []
    cache = {}

    def evaluate(batch, x, active=None):
        points = x.reshape(-1, x.shape[-1])
        if active is not None:
            full = np.full((len(points), len(FACTORS)), .5)
            full[:, active] = points
            points = full
        values = []
        for i, u in enumerate(points):
            key = tuple(u)
            if key not in cache:
                report = evaluator.evaluate_l1(perturb_config(base, u))
                cache[key] = (report.provenance.value, [*report.objectives, report.total_constraint_violation],
                              report.constraints)
            tag, y, g = cache[key]
            records.append([pid, batch, i, VERSION, tag, *u, *y, *g])
            values.append([*y, *g] if active is None else y)
        return np.asarray(values).reshape(*x.shape[:-1], -1)

    paths = morris(len(FACTORS), cfg["trajectories"], seed)
    responses = evaluate("Morris", paths)
    # Screen violations separately so a large penalty cannot mask a smaller one.
    responses[..., len(OUTPUTS):] = np.maximum(responses[..., len(OUTPUTS):], 0)
    mu, sd = effects(paths, responses)
    active = sorted(set(mu[:, mu.max(axis=0) > 0].argmax(axis=0)))
    screening = [dict(factor=f, output=o, mu_star=mu[j,k], sigma=sd[j,k], selected=j in active)
                 for j,f in enumerate(FACTORS) for k,o in enumerate((*OUTPUTS, *CONSTRAINT_NAMES))]
    print(pid, [FACTORS[j] for j in active], flush=True)
    d = len(active)
    paired = paired_design(d, cfg["sobol_power"], seed+1)
    y = evaluate("Saltelli", paired, active)
    est = indices(y)
    lo, hi = intervals(y, cfg["bootstrap"], seed+2)
    sensitivity = []
    for (t,j,k), value in np.ndenumerate(est):
        sensitivity.append(dict(index=["S1","ST"][t], factor=FACTORS[active[j]], output=OUTPUTS[k],
                                estimate=value, lower=lo[t,j,k], upper=hi[t,j,k], width=hi[t,j,k]-lo[t,j,k]))

    test = qmc.Sobol(d, seed=seed+3).random_base2(cfg["test_power"])
    truth = evaluate("holdout", test, active)
    scores = []
    for method, x in designs(d, cfg["oa_power"], seed+4).items():
        train = evaluate(method, x, active)
        coef = np.linalg.lstsq(x-x.mean(0), train-train.mean(0), rcond=None)[0]
        pred = (test-x.mean(0)) @ coef + train.mean(0)
        rmse = np.sqrt(((truth-pred)**2).mean(0))
        scores.append(dict(method=method, n=len(x), min_distance=pdist(x).min(),
                           discrepancy=qmc.discrepancy(x), **dict(zip(OUTPUTS, rmse))))
    df = pd.DataFrame(records, columns=["platform","batch","row","schema","provenance",
                                        *FACTORS,*OUTPUTS,*CONSTRAINT_NAMES])
    validate(df)
    path = OUT / f"{pid}.parquet"
    df.to_parquet(path, index=False)
    validate(pd.read_parquet(path))
    reduced = df[df.batch != "Morris"]
    stats = dict(reduced_feasible=int((reduced.CV <= 1e-9).sum()), reduced_rows=len(reduced),
                 violations={c:int((reduced[c]>0).sum()) for c in CONSTRAINT_NAMES},
                 seed=seed, rows=len(df), unique_calls=len(cache), factors=[FACTORS[j] for j in active],
                 converged=bool(np.all(hi-lo < .05)))
    return pid, stats, [pd.DataFrame(rows).assign(platform=pid, provenance="SIM-L1")
                        for rows in (screening, sensitivity, scores)]


def main():
    cfg = yaml.safe_load(CONFIG.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(pid, cfg["seed"]+100*i, cfg) for i,pid in enumerate(cfg["platforms"])]
    with ProcessPoolExecutor(cfg["workers"]) as pool:
        runs = list(pool.map(run, jobs))
    for i, name in enumerate(["morris","indices","sampling"]):
        pd.concat([tables[i] for _,_,tables in runs]).to_csv(OUT / f"{name}.csv", index=False)
    git = subprocess.run(["git","rev-parse","--verify","HEAD"], cwd=ROOT, capture_output=True, text=True)
    files = [CONFIG, Path(__file__).resolve(), *sorted((ROOT/"src").rglob("*.py")),
             *sorted((ROOT/"configs/platforms").glob("*.yaml"))]
    manifest = dict(schema=VERSION, provenance="SIM-L1", assumptions="Placeholder platforms, no physical tests",
                    host=platform.platform(), python=sys.version, config=cfg, git=git.stdout.strip() or None,
                    versions={m.__name__:m.__version__ for m in (np,pd,pyarrow,scipy,yaml)},
                    sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                    platforms={pid:stats for pid,stats,_ in runs})
    (OUT/"manifest.json").write_text(json.dumps(manifest, indent=2))
    print(manifest["platforms"])


if __name__ == "__main__":
    main()
