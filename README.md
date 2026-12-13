# LSV Chassis — Physics + AI Chassis Design for Low-Speed Four-Wheeled Vehicles

Industrial R&D project: golf carts, sightseeing vehicles, beach buggies, single-seat off-road vehicles.

## R8 交互式多点载荷、斜置多架构悬架与复杂路谱寻优试验台

双击 `Studio.command` 启动本机实时交互试验台，或运行 `make r8` 生成离线便携页 [Studio.html](results/studio/Studio.html)。支持在三维/俯视车体任意部位布置不同重量载荷、调节前后减震器三维空间安装倾角、对比四种悬架结构（螺旋弹簧被动、ECAS 空气悬架、CDC 磁流变半主动、48V 电磁主动悬架）、自定义复合试车场路谱并针对当前工况一键寻优与多维图表对比。详见 [使用与原理说明](docs/19_studio.md)。

## R7 多车型学习与工程知识库

双击 Learn.command，或运行 `make r7`。参见 [使用说明](docs/18_knowledge.md) 和 [合成示例报告](results/knowledge/demo/Knowledge.html)。

## R6 车辆数字孪生

双击 Twin.command 上传六份 CSV，或运行 `make r6` 做合成数据演示。参见 [采集和标定说明](docs/17_twin.md)、[输入模板](twin/blank) 和 [演示报告](results/twin/demo/Twin.html)。当前仅用合成数据验证流程。

## Status
| Phase | Status |
|---|---|
| 1 Literature review + roadmap | **Done (R0)** |
| 2 First-principle vehicle dynamics modelling & unified framework | **Done (R0, 8/8 verification test suites passed)** |
| 3 Metrics and Pareto selection | Simulation study available. Engineering target review pending |
| 4 Data, experimental design and sensitivity | Pilot complete. Interval convergence and calibration pending |
| 5 Surrogate benchmark | Paired pilot complete. Full selection pending |
| 6 | Mixed search pilot on four platforms, 16 study arms including ablations |
| 7 | Single-seed A–E comparison, 392 distinct designs. Confirmation pending |
| 8 | Offline review and local single-design recheck prototype. Engineer approval pending |

## 本机工作台

打开 [Chassis.html](results/study/Chassis.html) 或双击 Chassis.command。离线复算使用 Recheck.command。小规模实验可通过 `make reproduce` 重建。

- [本轮结果与方法](docs/10_local_study.md)
- [操作、部署和实测计划](docs/11_engineering.md)
- [研究与技术交底方向](docs/12_research.md)

## Documents
- [docs/00_technical_roadmap_and_experimental_plan.md](docs/00_technical_roadmap_and_experimental_plan.md) — architecture, phases, experimental plan, data requests, assumptions, risks
- [docs/01_phase1_literature_review.md](docs/01_phase1_literature_review.md) — state-of-the-art review with verification-tagged references
- [docs/02_phase2_vehicle_dynamics_theory_and_verification.md](docs/02_phase2_vehicle_dynamics_theory_and_verification.md) — first-principles derivations (1-DOF -> 14-DOF, nonlinear suspension/tires, Bekker-Wong soft soil) & verification report

- [Phase 3 selection and exceptions](docs/03_metrics_and_selection.md)
- [Phase 4 pilot results and calibration protocol](docs/04_data_and_calibration.md)

- [Phase 5 benchmark and reproduction](docs/05_surrogate_benchmark.md)

## Layout
```
src/lsvchassis/
  dynamics/    L0 analytical, L1 linear, L2 nonlinear models (Phase 2)
  metrics/     ride/handling/safety/energy/cost metrics (Phase 3)
  data/        schema, provenance tags, storage (Phase 4)
  doe/         samplers, sensitivity analysis (Phase 4)
  surrogates/  RSM, GP, RF, XGB, MLP ensembles, MF-GP, residual models (Phase 5)
  optim/       NSGA-II/III, MOBO, CMA-ES, mixed-variable handling (Phase 6)
configs/       platform and experiment YAML configs (seeds included)
experiments/   benchmark drivers (Phase 7)
results/       run outputs with manifest.json (git hash, versions, provenance)
app/           engineer-facing prototype (Phase 8)
tests/         unit / verification tests
```

## Data honesty
Every dataset carries a provenance tag (`src/lsvchassis/data/provenance.py`). No physical test data exist yet; nothing produced so far is measured data.

## Quick check
```bash
python3 scripts/check_env.py
MPLCONFIGDIR=/tmp/mpl PYTHONPATH=src python3 -m unittest discover -s tests -v
MPLCONFIGDIR=/tmp/mpl PYTHONPATH=src python3 scripts/run_phase2_verification.py
```

## Study commands

Run from the repository root. Phase 4 uses the shared design mapping and can run without regenerating Phase 3. The off-road check reads the Phase 4 pilot.

```bash
MPLCONFIGDIR=/tmp/mpl PYTHONPATH=src python3 scripts/run_phase3_analysis.py
PYTHONPATH=src python3 scripts/run_phase4.py
PYTHONPATH=src python3 scripts/check_phase4_offroad.py
```

- [CUDA deployment and validation](docs/05_cuda.md)

## R2 · 路面复核和参数接入

打开 [Chassis-R2.html](results/study/Chassis-R2.html) 或双击 Chassis.command。R2 默认只列五次约束均通过的前沿方案。切换到单人越野车可查看独立的十路面对比。调整参数后的 Recheck.command 现在复算五条路面。R1 仍作为原始研究快照保留。

- [复核报告与复现方法](docs/13_validation.md)
- [四份 CSV 的填写说明](intake/README.md)，双击 Import.command 导入一个目录。示例均为人工合成。

## R3 · 供应商目录与偏差诊断

[目录演示](results/catalog/demo/Catalog.html) · [CSV 模板说明](catalog/README.md) · [十种子复核结果](docs/14_catalog.md)

双击 Catalog.command 选择输入目录。命令行可执行 `make catalog` 运行演示，`make ten` 使用已有快照重复代理模型试验。所有本轮供应商及观测数据都是合成示例。

## R4 · 双车三维回放

双击 Drive.command 启动 [虚拟试车台](results/drive/Drive.html)，Trial.command 重算自选目录及工况。[使用与验证说明](docs/15_drive.md) · [对比视频](results/drive/Replay.mp4) · [导出报告示例](results/drive/Report.html)

## R5 · 智能底盘逆向设计

双击 Inverse.command 输入六项需求，在本机重新搜索并生成多方案报告和三维回放。单独的 [逆向设计工作台](results/inverse/Inverse.html) 可离线查看四个预设，导出需求后用 Solve.command 复算。

[输入说明、变量范围和验证结果](docs/16_inverse.md) · [自定义案例报告](results/inverse/custom/Report.html) · [自定义试车页](results/inverse/custom/Drive.html)
