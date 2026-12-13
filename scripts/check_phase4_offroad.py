"""Diagnostic cross-check at three distinct L1 lift-off residual ranks."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from lsvchassis.doe.design import FACTORS, perturb_config
from lsvchassis.data.simulation import validate
from lsvchassis.dynamics import VehicleConfig
from lsvchassis.metrics import ChassisPerformanceEvaluator, CONSTRAINT_NAMES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/phase4"


def main():
    base = VehicleConfig.from_yaml(ROOT/"configs/platforms/offroad_single.yaml")
    evaluator = ChassisPerformanceEvaluator.for_config(base)
    df = pd.read_parquet(OUT/"offroad_single.parquet")
    validate(df)
    points = df[df.batch != "Morris"].drop_duplicates(list(FACTORS)).sort_values(CONSTRAINT_NAMES[1])
    rows = []
    for rank, i in [("min",0),("middle",len(points)//2),("max",-1)]:
        point = points.iloc[i]
        cfg = perturb_config(base, point[list(FACTORS)].to_numpy(dtype=float))
        report = evaluator.evaluate_l2(cfg, seed=42)
        for tag, values, cv in [(point.provenance, point[list(CONSTRAINT_NAMES)], point.CV),
                                (report.provenance.value, report.constraints, report.total_constraint_violation)]:
            rows.append(dict(platform=point.platform, batch=point.batch, row=point.row, rank=rank,
                             provenance=tag, L2_seed=42, CV=cv, **dict(zip(CONSTRAINT_NAMES, values))))
    # Probe repeatability of the least severe L1 case across road realizations.
    point = points.iloc[0]
    cfg = perturb_config(base, point[list(FACTORS)].to_numpy(dtype=float))
    with ProcessPoolExecutor(4) as pool:
        jobs = {seed:pool.submit(evaluator.evaluate_l2, cfg, seed=seed) for seed in range(43,47)}
        for seed, job in jobs.items():
            report = job.result()
            rows.append(dict(platform=point.platform, batch=point.batch, row=point.row, rank="min",
                             provenance=report.provenance.value, L2_seed=seed, CV=report.total_constraint_violation,
                             **dict(zip(CONSTRAINT_NAMES, report.constraints))))
    result = pd.DataFrame(rows)
    result.to_csv(OUT/"offroad_check.csv", index=False)
    print(result[["rank","provenance","CV",CONSTRAINT_NAMES[1]]])


if __name__ == "__main__":
    main()
