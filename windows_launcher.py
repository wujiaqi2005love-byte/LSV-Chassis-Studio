"""Windows standalone .exe entry point for LSV Chassis Studio (R8)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Ensure bundled src/ and root are importable in both source and PyInstaller frozen modes
if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
    base = Path(sys._MEIPASS)
else:
    base = Path(__file__).resolve().parent

for p in (str(base / "src"), str(base)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from app.r8 import build_demo_file, serve  # noqa: E402


def main() -> None:
    if "--demo" in sys.argv:
        out = build_demo_file()
        print("Built standalone HTML:", out, flush=True)
        return
    print("=" * 66)
    print("  LSV Chassis Studio (R8) · 低速四轮车多载荷与多架构悬架寻优工作台")
    print("  正在启动本机动力学求解服务并自动打开浏览器，请勿关闭此服务窗口…")
    print("  (按 Ctrl+C 或直接关闭本窗口即可停止后台服务)")
    print("=" * 66, flush=True)
    serve()


if __name__ == "__main__":
    main()
