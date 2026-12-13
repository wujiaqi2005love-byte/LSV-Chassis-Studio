# Phase 5 CUDA 与本机复核

从 Mac 终端执行以下命令。需要能连接目标 Linux 主机，首次连接请核对主机指纹。脚本使用系统 SSH 交互认证，不保存密码。

```bash
cd /Users/jiaqi/Desktop/减震器
bash scripts/deploy_cuda.sh
```

部署脚本在远端用户目录创建独立文件夹和 Python 虚拟环境，上传源代码、配置和原始 128 条测试基准。需 Python 3.11 以上、支持 CUDA 12 或 13 的 NVIDIA 驱动和安装 Python 依赖的网络。用 CuPy NVRTC 编译双精度内核，每个线程处理一个设计的一档负载。每批默认最多 64 个设计。CPU 负责准备路面、指标计算、L1、模型拟合和观光车转向。远端先运行 128 个设计的数值检查，若失败则停止。在验证通过后运行试验规模的配对仿真和训练，将结果下载到本机独立目录。脚本不会启动 48,000 组长任务。

在已部署的远端目录内续跑时使用以下命令，避免新建目录后丢失缓存复用机会。

```bash
source .venv/bin/activate
export PYTHONPATH=src LSV_BACKEND=cuda
python scripts/check_phase5_solver.py --backend cuda
python scripts/phase5_data.py --mode pilot
python scripts/run_phase5.py --mode pilot
```

如需完整规模，先复核验证报告和运行时间，再将最后两条命令的 pilot 换成 full。通过 LSV_BACKEND 分开 numpy、cpp 和 cuda 三个结果目录。NumPy 旧版数据仍保存在 results/phase5 下，因评估器重构导致源代码哈希变化，新运行 NumPy 数据生成命令会重新计算。基准验证直接读取原始 paired.parquet。

## 本机验证

通过 `PYTHONPATH=src python3 scripts/check_phase5_solver.py --backend cpp` 编译同一份 solver.cu 的 C++ 路径。对照 4 款车型各 32 个设计，每项要求绝对偏差不超过 1e-7 加相对偏差 1e-6 的容许量，且逐项约束判定一致。初版观光车转向的操稳指标和侧翻约束偏差达 0.0134 和 0.0372，现已对该工况保留原始 CPU 求解。修正后的 1,920 项对比最大绝对偏差约 5.48e-13，无判定翻转。详见 results/phase5_cpp/validation.json。该验证不覆盖 NVIDIA 编译器、显存或设备吞吐量。远端若出现数值不一致，请保留 validation.json，并用同一机器上的 NumPy 对照排查差异。
