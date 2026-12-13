"""R8 interactive multi-load, angled multi-architecture suspension & custom road workbench server and builder."""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import webbrowser

from lsvchassis.dynamics import VehicleConfig
from lsvchassis.metrics.scenarios import SCENARIO_PROFILES

from app.studio import ARCHITECTURES, DEFAULT_LOAD_ZONES, PLATFORMS, ROAD_PRESETS, ROOT
from app.studio_optim import optimize_for_load_and_road, simulate_pair_interactive, summarize_design_params
from app.studio import ExtendedChassisSpec

def _resolve_writable_out() -> Path:
    if getattr(sys, "frozen", False):
        p = Path.home() / "Documents" / "LSV-Chassis-Studio" / "results" / "studio"
        p.mkdir(parents=True, exist_ok=True)
        return p
    cand = ROOT / "results/studio"
    try:
        cand.mkdir(parents=True, exist_ok=True)
        probe = cand / ".write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return cand
    except OSError:
        p = Path.home() / "Documents" / "LSV-Chassis-Studio" / "results" / "studio"
        p.mkdir(parents=True, exist_ok=True)
        return p


OUT = _resolve_writable_out()

CONSTRAINT_LABELS = [
    "C1 悬架行程与防触底",
    "C2 车轮离地悬空时限",
    "C3 偏载静态侧翻系数 SSF",
    "C4 动态横向载荷转移 LTR",
    "C5 前后轴制动抱死顺序",
    "C6 重载最小离地间隙",
    "C7 斜置等效安装比包络",
    "C8 轮胎动载系数上限",
    "C9 空满载车身固有频率带",
]


def platform_catalog() -> dict:
    cat = {}
    for pid, title in PLATFORMS.items():
        cfg = VehicleConfig.from_yaml(ROOT / f"configs/platforms/{pid}.yaml")
        prof = SCENARIO_PROFILES[pid]
        spec = ExtendedChassisSpec(
            angle_lat_front_deg=cfg.front_suspension.damper_angle_deg,
            angle_long_front_deg=4.0,
            angle_lat_rear_deg=cfg.rear_suspension.damper_angle_deg,
            angle_long_rear_deg=-6.0,
        )
        cat[pid] = {
            "id": pid,
            "title": title,
            "curb_mass": cfg.curb_mass,
            "max_payload_mass": cfg.max_payload_mass,
            "wheelbase": cfg.wheelbase,
            "track_front": cfg.track_front,
            "track_rear": cfg.track_rear,
            "cg_a_curb": cfg.cg_a_curb,
            "cg_h_curb": cfg.cg_h_curb,
            "iyy_curb": cfg.iyy_curb,
            "ixx_curb": cfg.ixx_curb,
            "izz_curb": cfg.izz_curb,
            "ground_clearance_curb": cfg.ground_clearance_curb,
            "max_speed_kmh": cfg.max_speed_kmh,
            "default_speed_kmh": round(0.72 * cfg.max_speed_kmh, 1),
            "unsprung_front_corner": cfg.front_suspension.unsprung_mass_corner,
            "unsprung_rear_corner": cfg.rear_suspension.unsprung_mass_corner,
            "tire_radius_f": cfg.front_tire.unloaded_radius,
            "tire_radius_r": cfg.rear_tire.unloaded_radius,
            "tire_width_f": cfg.front_tire.width,
            "tire_width_r": cfg.rear_tire.width,
            "tire_kt_f": cfg.front_tire.k_vertical,
            "tire_kt_r": cfg.rear_tire.k_vertical,
            "tire_ct_f": cfg.front_tire.c_vertical,
            "tire_ct_r": cfg.rear_tire.c_vertical,
            "roll_center_f": cfg.front_suspension.roll_center_height,
            "roll_center_r": cfg.rear_suspension.roll_center_height,
            "spring_track_f": cfg.front_suspension.spring_track,
            "spring_track_r": cfg.rear_suspension.spring_track,
            "topology_f": cfg.front_suspension.topology,
            "topology_r": cfg.rear_suspension.topology,
            "seat_x_from_cg": prof.worst_seat_x_from_cg_m,
            "seat_y_from_cg": prof.worst_seat_y_from_cg_m,
            "obstacle_ref_m": prof.obstacle_height_m,
            "limits": {
                "min_jounce_margin_mm": prof.constraints.min_jounce_clearance_margin_mm,
                "max_bumpstop_pen_mm": prof.constraints.max_bumpstop_penetration_mm,
                "max_liftoff_frac": prof.constraints.max_liftoff_fraction_random,
                "max_liftoff_ms": prof.constraints.max_contiguous_liftoff_ms,
                "min_ssf": prof.constraints.min_ssf_laden,
                "max_ltr": prof.constraints.max_dynamic_ltr,
                "min_clearance_mm": prof.constraints.min_laden_ground_clearance_mm,
                "min_mr": prof.constraints.min_motion_ratio,
                "max_mr": prof.constraints.max_motion_ratio,
                "max_dlc": prof.constraints.max_dynamic_load_coeff,
                "freq_lo": prof.constraints.ride_freq_band_hz[0],
                "freq_hi": prof.constraints.ride_freq_band_hz[1],
            },
            "defaults": summarize_design_params(cfg, spec),
            "default_loads": DEFAULT_LOAD_ZONES[pid],
        }
    return cat


def build_initial_bundle(server: bool = False) -> dict:
    """Precompute an initial multi-architecture optimization run on golf_cart proving ground for instant startup."""
    pid = "golf_cart"
    loads = DEFAULT_LOAD_ZONES[pid]
    road_cfg = dict(ROAD_PRESETS["proving_ground"], preset_id="proving_ground")
    initial_opt = optimize_for_load_and_road(
        pid,
        loads,
        road_cfg,
        arch_mode="auto_compare",
        optimize_angles=True,
        goal="balanced",
    )
    return {
        "server": server,
        "platforms": platform_catalog(),
        "architectures": ARCHITECTURES,
        "road_presets": ROAD_PRESETS,
        "constraint_labels": CONSTRAINT_LABELS,
        "initial_loads": loads,
        "initial_road": road_cfg,
        "initial_result": initial_opt,
    }


def render_html(bundle: dict) -> str:
    template = (ROOT / "app/studio.html").read_text(encoding="utf-8")
    payload = json.dumps(bundle, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    return template.replace("__STUDIO_DB__", payload)


def build_demo_file(dest: Path | None = None) -> Path:
    out_dir = dest or OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = build_initial_bundle(server=False)
    html = render_html(bundle)
    target = out_dir / "Studio.html"
    target.write_text(html, encoding="utf-8")
    (out_dir / "initial_summary.json").write_text(
        json.dumps(
            {
                "platform": bundle["initial_result"]["platform"],
                "total_evaluated": bundle["initial_result"]["total_evaluated"],
                "feasible_count": bundle["initial_result"]["feasible_count"],
                "cars": [
                    {
                        "id": c["id"],
                        "name": c["name"],
                        "arch": c["arch"],
                        "feasible": c["feasible"],
                        "wk_rms": c["trace"]["metrics"]["wk_rms"],
                        "peak_acc": c["trace"]["metrics"]["peak_acc"],
                        "cost_usd": c["trace"]["metrics"]["cost"]["total_usd"],
                    }
                    for c in bundle["initial_result"]["cars"]
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return target


def serve() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    cached_page = render_html(build_initial_bundle(server=True)).encode("utf-8")

    class StudioHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            return

        def reply(self, code: int, body: bytes | dict, mime: str = "application/json") -> None:
            if isinstance(body, dict):
                raw = json.dumps(body, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
            else:
                raw = body
            self.send_response(code)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.headers.get("Host") != host:
                return self.reply(403, {"error": "Forbidden host"})
            if self.path in ("/", "/Studio.html"):
                return self.reply(200, cached_page, "text/html")
            if self.path == "/api/health":
                return self.reply(200, {"ok": True, "engine": "cpp_rk4"})
            return self.reply(404, {"error": "Not found"})

        def do_POST(self) -> None:
            if (
                self.headers.get("Host") != host
                or self.headers.get("Origin") != "http://" + host
                or "application/json" not in (self.headers.get("Content-Type") or "")
            ):
                return self.reply(403, {"error": "Forbidden origin"})
            if self.path not in ("/api/simulate", "/api/optimize"):
                return self.reply(404, {"error": "Unknown endpoint"})
            if not lock.acquire(blocking=True, timeout=15.0):
                return self.reply(409, {"error": "本机求解器正忙，请稍候重试"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 262144:
                    raise ValueError("请求数据大小超出限制")
                req = json.loads(self.rfile.read(length))
                if self.path == "/api/simulate":
                    res = simulate_pair_interactive(req)
                    return self.reply(200, res)
                else:
                    res = optimize_for_load_and_road(
                        platform_id=str(req.get("platform", "golf_cart")),
                        loads=req.get("loads") or [],
                        road_cfg=req.get("road") or ROAD_PRESETS["proving_ground"],
                        arch_mode=str(req.get("arch_mode", "auto_compare")),
                        optimize_angles=bool(req.get("optimize_angles", True)),
                        goal=str(req.get("goal", "balanced")),
                        budget_usd=float(req["budget_usd"]) if req.get("budget_usd") else None,
                        baseline_overrides=req.get("carA") or {},
                    )
                    # Persist snapshot run folder
                    run_dir = Path(tempfile.mkdtemp(prefix="run-", dir=OUT))
                    (run_dir / "request.json").write_text(json.dumps(req, ensure_ascii=False, indent=2), encoding="utf-8")
                    (run_dir / "scatter.json").write_text(json.dumps(res["scatter"], ensure_ascii=False, indent=2), encoding="utf-8")
                    try:
                        res["saved_dir"] = str(run_dir.relative_to(ROOT))
                    except ValueError:
                        res["saved_dir"] = str(run_dir)
                    return self.reply(200, res)
            except (KeyError, TypeError, ValueError) as err:
                return self.reply(400, {"error": str(err)})
            except Exception as err:
                print("R8 error:", err, flush=True)
                return self.reply(500, {"error": "动力学计算异常: " + str(err)})
            finally:
                lock.release()

    try:
        server = ThreadingHTTPServer(("127.0.0.1", 0), StudioHandler)
    except OSError:
        target = build_demo_file()
        print(target, flush=True)
        if not os.getenv("LSV_NO_BROWSER"):
            webbrowser.open(target.as_uri())
        return

    with server:
        host = f"127.0.0.1:{server.server_port}"
        url = f"http://{host}/"
        # Also refresh static Studio.html so Finder opening is always up to date
        build_demo_file()
        print("LSV R8 交互式底盘寻优与多架构虚拟试车台已启动:", url, flush=True)
        if not os.getenv("LSV_NO_BROWSER"):
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LSV R8 Interactive Chassis Studio")
    parser.add_argument("--demo", action="store_true", help="Build standalone results/studio/Studio.html without starting HTTP server")
    parser.add_argument("--out", type=Path, default=None, help="Optional output directory for --demo")
    args = parser.parse_args()
    if args.demo:
        target = build_demo_file(args.out)
        print(target, flush=True)
    else:
        serve()
