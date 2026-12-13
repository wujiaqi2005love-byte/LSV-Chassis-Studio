"""Build turnkey Windows QuickStart & Installer ZIP package locally."""
from __future__ import annotations

from pathlib import Path
import zipfile

from app.r8 import build_demo_file
from app.studio import ROOT

INSTALL_BAT = """@echo off
chcp 65001 >nul
title LSV Chassis Studio - Windows 一键安装与启动向导
echo ======================================================================
echo   LSV Chassis Studio (R8) · 低速四轮车多载荷与多架构悬架寻优试验台
echo ======================================================================
echo.
set "APP_DIR=%~dp0"
cd /d "%APP_DIR%"

:: Create Windows Desktop Shortcut automatically via PowerShell
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$ws = New-Object -ComObject WScript.Shell; " ^
  "$s1 = $ws.CreateShortcut([Environment]::GetFolderPath('Desktop') + '\\LSV底盘寻优工作台.lnk'); " ^
  "$s1.TargetPath = '%APP_DIR%启动实时动力学工作台.bat'; " ^
  "$s1.WorkingDirectory = '%APP_DIR%'; " ^
  "$s1.IconLocation = 'shell32.dll,21'; " ^
  "$s1.Save(); " ^
  "$s2 = $ws.CreateShortcut([Environment]::GetFolderPath('Desktop') + '\\LSV底盘工作台(免安装离线版).lnk'); " ^
  "$s2.TargetPath = '%APP_DIR%LSV-Studio-免安装直接打开.html'; " ^
  "$s2.WorkingDirectory = '%APP_DIR%'; " ^
  "$s2.Save();"
echo [√] 已在桌面创建快捷方式：LSV底盘寻优工作台

where python >nul 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [提示] 未检测到系统 Python 3.11+ 环境，正在为您直接打开【免安装离线完整交互版】...
    start "" "%APP_DIR%LSV-Studio-免安装直接打开.html"
    echo [√] 已在默认浏览器中启动交互式三维工作台！
    pause
    exit /b 0
)

if not exist ".venv\\Scripts\\python.exe" (
    echo [1/2] 正在创建独立 Python 运行环境 (.venv)...
    python -m venv .venv
)
echo [2/2] 正在配置科学计算依赖 (numpy, scipy, scikit-learn, pyyaml)...
".venv\\Scripts\\python.exe" -m pip install --upgrade pip -q
".venv\\Scripts\\pip.exe" install numpy scipy scikit-learn pyyaml -q

echo.
echo [√] 安装完成！正在启动本机动力学与多目标寻优服务...
call "%APP_DIR%启动实时动力学工作台.bat"
"""

RUN_BAT = """@echo off
chcp 65001 >nul
title LSV Chassis Studio (R8) 实时动力学服务
set "APP_DIR=%~dp0"
cd /d "%APP_DIR%"
set "PYTHONPATH=%APP_DIR%src;%APP_DIR%"
if exist ".venv\\Scripts\\python.exe" (
    ".venv\\Scripts\\python.exe" windows_launcher.py
) else (
    where python >nul 2>nul
    if %ERRORLEVEL% EQU 0 (
        python windows_launcher.py
    ) else (
        start "" "%APP_DIR%LSV-Studio-免安装直接打开.html"
    )
)
"""

README_WIN = """======================================================================
LSV Chassis Studio (R8) — Windows 安装与使用说明
======================================================================

本发行版提供三种开箱即用的 Windows 运行方式：

【方式一：Windows 64位独立安装包 (.exe)】（推荐，无需安装 Python）
  在 GitHub Releases 页面下载：
    LSV-Chassis-Studio-Setup-v1.0.0-win64.exe
  双击按向导完成安装（支持自动创建桌面快捷方式，内置预编译 C++17 RK4 动力学内核 DLL）。

【方式二：免安装即开即用版（0 依赖）】
  解压本压缩包后，直接双击：
    LSV-Studio-免安装直接打开.html
  使用 Edge / Chrome 浏览器即可直接运行三维多点载荷拖拽、减震器三维角度调节、
  四种悬架（螺旋弹簧/ECAS空气悬架/CDC磁流变/48V电磁主动）切换、自定义复杂路谱与离线寻优！

【方式三：Python 本地环境一键配置启动】
  若电脑已安装 Python 3.11+，双击：
    一键安装并启动_LSV底盘工作台.bat
  脚本将自动创建桌面快捷方式、配置独立虚拟环境并启动本机实时求解服务器。
"""


def build_zip(version: str = "1.0.0") -> Path:
    dist = ROOT / "dist"
    dist.mkdir(parents=True, exist_ok=True)
    html_dir = dist / "_win_html"
    studio_html = build_demo_file(html_dir)

    zip_path = dist / f"LSV-Chassis-Studio-Windows-QuickStart-v{version}.zip"
    root_prefix = f"LSV-Chassis-Studio-v{version}-Windows/"

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr(root_prefix + "一键安装并启动_LSV底盘工作台.bat", INSTALL_BAT.replace("\n", "\r\n").encode("utf-8"))
        zf.writestr(root_prefix + "启动实时动力学工作台.bat", RUN_BAT.replace("\n", "\r\n").encode("utf-8"))
        zf.writestr(root_prefix + "Windows安装与使用说明.txt", README_WIN.replace("\n", "\r\n").encode("utf-8"))
        zf.write(studio_html, root_prefix + "LSV-Studio-免安装直接打开.html")
        zf.write(ROOT / "windows_launcher.py", root_prefix + "windows_launcher.py")
        zf.write(ROOT / "pyproject.toml", root_prefix + "pyproject.toml")
        zf.write(ROOT / "README.md", root_prefix + "README.md")

        for folder in ("app", "src", "configs", "docs"):
            for p in sorted((ROOT / folder).rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts and not p.name.startswith(".") and p.suffix not in (".pyc", ".so", ".dll"):
                    rel = p.relative_to(ROOT).as_posix()
                    zf.write(p, root_prefix + rel)

    return zip_path


if __name__ == "__main__":
    out = build_zip("1.0.0")
    print(f"Built Windows QuickStart package: {out} ({out.stat().st_size / 1024:.1f} KB)")
