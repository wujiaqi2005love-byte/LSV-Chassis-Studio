"""Bundle just the Phase 5 compute code and paired reference into one notebook."""
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

root = Path(__file__).resolve().parents[1]
files = [*sorted((root/"src/lsvchassis").rglob("*.py")),root/"src/lsvchassis/accelerated/solver.cu",
         root/"configs/phase5.yaml", *sorted((root/"configs/platforms").glob("*.yaml")),
         root/"results/phase5/pilot/paired.parquet"]
files.extend(root/"scripts"/f"{s}.py" for s in ["phase5_data","check_phase5_solver","run_phase5","phase5_selection"])
buf = io.BytesIO()
with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as z:
    for file in files:
        z.write(file,file.relative_to(root))
digest = hashlib.sha256(buf.getvalue()).hexdigest()
payload = base64.b64encode(buf.getvalue()).decode()
cells = []
def add(source, kind="code"):
    cell = dict(cell_type=kind,metadata={"id":f"lsv{len(cells)}"},source=source.strip().splitlines(True))
    if kind=="code":
        compile(source.strip(),"cell","exec")
        cell.update(outputs=[],execution_count=None)
    cells.append(cell)

add("""# 低速四轮车底盘 · Phase 5 CUDA
选择 **GPU** 运行时后执行全部单元。默认验证四款车共 128 个设计，随后训练并比较 10 种方法。全部数据来自仿真。观光车转向使用原版 CPU 计算。

本文件包含完整试验所需源码与基准数据。无需挂载云盘。结果会打包下载，断开运行时前请保存。""","markdown")
add(r'''# @title 1 · 检查 GPU 并准备依赖
import os, sys, subprocess, pathlib, importlib.util, re, json, shutil
from pathlib import Path
def run(*args):
    subprocess.run(list(args), check=True)
if not shutil.which("nvidia-smi"):
    raise RuntimeError("请在「运行时 → 更改运行时类型」选择 GPU，然后重新运行。")
info = subprocess.check_output(["nvidia-smi"],text=True)
print(info)
packages = []
for module, pkg in [("yaml","pyyaml"),("pyarrow","pyarrow"),("xgboost","xgboost"),("sklearn","scikit-learn"),("pandas","pandas"),("scipy","scipy")]:
    if importlib.util.find_spec(module) is None:
        packages.append(pkg)
if importlib.util.find_spec("cupy") is None:
    major = re.search(r"CUDA Version:\s*(\d+)", info).group(1)
    if major not in ("12","13"):
        raise RuntimeError("需要支持 CUDA 12 或 13 的驱动")
    packages.append("cupy-cuda"+major+"x[ctk]")
if packages:
    run(sys.executable,"-m","pip","install","-q",*packages)
run(sys.executable,"-c","import cupy as cp; print(cp.cuda.runtime.getDeviceProperties(0)['name']); print(cp.arange(8).sum().get())")
''')
add('''# @title 2 · 解压内置项目和基准数据
import base64, hashlib, io, zipfile, yaml
payload = base64.b64decode("'''+payload+'''")
assert hashlib.sha256(payload).hexdigest()=="'''+digest+'''"
work = Path("/content/LSV-'''+digest[:10]+'''")
work.mkdir(exist_ok=True)
with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    archive.extractall(work)
os.chdir(work)
config = Path("configs/phase5.yaml")
cfg = yaml.safe_load(config.read_text())
cfg["workers"] = min(4,len(os.sched_getaffinity(0)))
config.write_text(yaml.safe_dump(cfg))
os.environ.update(PYTHONPATH=str(work/"src"),LSV_BACKEND="cuda",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
out = work/"results/phase5_cuda"
print(work, "CPU workers",cfg["workers"])
''')
add('''# @title 3 · 对照 128 个设计的 1,920 个指标
verified = False
run(sys.executable,"-u","scripts/check_phase5_solver.py","--backend","cuda")
report = json.loads((out/"validation.json").read_text())
verified = len(report["platforms"])==4 and all(v["passed"] for v in report["platforms"].values())
assert verified
print(report["device"], "通过校验")
''')
add('''# @title 4 · 仿真、训练与独立测试
if not verified:
    raise RuntimeError("请先完成数值验证")
run(sys.executable,"-u","scripts/phase5_data.py","--mode","pilot","--batch","32")
run(sys.executable,"-u","scripts/run_phase5.py","--mode","pilot")
''')
add('''# @title 5 · 结果对照与下载
import pandas as pd
scores = pd.read_csv(out/"pilot/metrics.csv")
decisions = pd.read_csv(out/"pilot/decisions.csv")
assert len(scores)==600 and len(decisions)==40
ride = scores[scores.target.str.startswith("J1")].groupby("method")[["rmse","coverage"]].mean()
summary = ride.join(decisions.groupby("method")[["false_pass","false_reject"]].sum()).sort_values("rmse")
display(summary)
summary.to_csv(out/"summary.csv")
from google.colab import files
files.download(shutil.make_archive("/content/LSV-Phase5-results","zip",out))
''')
nb = dict(nbformat=4,nbformat_minor=0,metadata={"accelerator":"GPU","kernelspec":{"name":"python3","display_name":"Python 3"},"colab":{"name":"LSV-Phase5-CUDA.ipynb","provenance":[]}},cells=cells)
(root/"LSV-Phase5-CUDA.ipynb").write_text(json.dumps(nb,ensure_ascii=False))
print(len(files),len(buf.getvalue()),digest)
