"""Run Phase 2 first-principles verification studies and generate all plots & metrics JSON.

Outputs written to results/phase2/:
  - verification_metrics.json       (exact numerical exit-gate verification results + provenance)
  - platform_fidelity_summary.csv   (L0, L1, L2 baseline metrics across all 4 platforms & load cases)
  - figures/fig01_1dof_2dof_frf_and_tradeoff.png
  - figures/fig02_halfcar_pitch_wheelbase_filtering.png
  - figures/fig03_nonlinear_suspension_tire_soil.png
  - figures/fig04_7dof_asymmetric_obstacle_response.png
  - figures/fig05_14dof_coupled_jturn_and_braking.png
  - figures/fig06_four_platforms_load_and_convergence.png
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lsvchassis.data.provenance import Provenance
from lsvchassis.dynamics import (
    DriverControls,
    FullVehicle7DOFVertical,
    FullVehicle14DOFL2,
    GRAVITY,
    HalfCarPitchModel,
    LinearBicycleModel,
    QuarterCarModel,
    RollPlaneModel,
    SOIL_PRESETS,
    SingleDOFSprungModel,
    UnifiedChassisSimulator,
    VehicleConfig,
    damper_component_force,
    dugoff_forces,
    evaluate_soft_soil_wheel,
    generate_kerb_step_profile,
    generate_speed_hump_profile,
    magic_formula_forces,
    spring_component_force,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PLATFORM_DIR = REPO_ROOT / "configs" / "platforms"
OUT_DIR = REPO_ROOT / "results" / "phase2"
FIG_DIR = OUT_DIR / "figures"

PLATFORMS = ["golf_cart", "sightseeing", "beach_buggy", "offroad_single"]
PLATFORM_LABELS = {
    "golf_cart": "Golf Cart (GC)",
    "sightseeing": "Sightseeing (SS)",
    "beach_buggy": "Beach Buggy (BB)",
    "offroad_single": "Single-Seat Off-Road (SO)",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 180,
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "legend.fontsize": 8.2,
        }
    )


def plot_fig01_1dof_2dof(cfgs: dict[str, VehicleConfig]) -> dict:
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.2))

    # Panel A: 1-DOF analytical vs numerical time-domain harmonic sweep
    ax = axes[0]
    m1 = SingleDOFSprungModel(sprung_mass=140.0, k_eq=18000.0, c_eq=850.0)
    f_grid = np.linspace(0.2, 8.0, 250)
    frf1 = m1.frequency_response(f_grid)
    ax.plot(f_grid, frf1["mag_disp"], lw=2.0, label="Analytical L1 $|H_{z_s/z_r}(f)|$")

    test_freqs = [0.8, 1.4, 1.8, 2.4, 3.5, 5.5]
    num_pts = []
    ana_pts = list(m1.frequency_response(np.array(test_freqs))["mag_disp"])
    for fx in test_freqs:
        w = 2.0 * math.pi * fx
        amp = 0.01
        mh = SingleDOFSprungModel(
            sprung_mass=140.0,
            k_eq=18000.0,
            c_eq=850.0,
            base_fn=lambda t, w=w, a=amp: (a * math.sin(w * t), a * w * math.cos(w * t)),
        )
        t_end = max(8.0, 14.0 / fx)
        rh = mh.simulate((0.0, t_end), dt=0.002, method="RK4_FIXED")
        st = rh.t >= 0.72 * t_end
        num_pts.append(float(np.max(np.abs(rh.states[st, 0])) / amp))
    ax.scatter(test_freqs, num_pts, color="crimson", zorder=5, s=36, label="RK4 Time-Domain Sweep")
    ax.axvline(math.sqrt(2.0) * m1.analytical_summary().natural_freq_hz, ls="--", color="gray", lw=1.0, label="$\\sqrt{2} f_n$ isolation onset")
    ax.set_xlabel("Excitation Frequency $f$ [Hz]")
    ax.set_ylabel("Displacement Transmissibility [-]")
    ax.set_title("(a) 1-DOF FRF vs Time-Domain RK4")
    ax.legend()

    max_frf_err = float(np.max(np.abs(np.array(num_pts) - np.array(ana_pts)) / np.array(ana_pts)))

    # Panel B: 2-DOF Quarter-Car body & wheel-hop acceleration FRF across damping ratios
    ax = axes[1]
    cfg_gc = cfgs["golf_cart"]
    f2 = np.logspace(-0.4, 1.5, 300)
    for c_val, lbl in [(400.0, "$c_s = 400$ N·s/m (underdamped)"), (1100.0, "$c_s = 1100$ N·s/m (nominal)"), (2600.0, "$c_s = 2600$ N·s/m (stiff)")]:
        qc = QuarterCarModel(m_s=135.0, m_u=20.0, k_s=15000.0, c_s=c_val, k_t=cfg_gc.front_tire.k_vertical, nonlinear=False)
        frf2 = qc.frequency_response(f2)
        ax.loglog(f2, np.abs(frf2["H_acc"]), lw=1.8, label=lbl)
    ax.set_xlabel("Frequency $f$ [Hz]")
    ax.set_ylabel("$|H_{\\ddot{z}_s / z_r}(f)|$ [$\\mathrm{s^{-2}}$]")
    ax.set_title("(b) 2-DOF Quarter-Car Body Accel FRF (Invariant Points)")
    ax.legend()

    # Panel C: Gobbi-Mastinu analytical Pareto conflict (Ride Comfort vs Dynamic Tire Load vs Damping c_s)
    ax = axes[2]
    cs_sweep = np.linspace(250.0, 3600.0, 140)
    acc_list, dl_list = [], []
    for cs in cs_sweep:
        qc = QuarterCarModel(m_s=135.0, m_u=20.0, k_s=15000.0, c_s=float(cs), k_t=cfg_gc.front_tire.k_vertical, nonlinear=False, speed_mps=6.0)
        s0 = qc.analytical_l0_iso8608("C")
        acc_list.append(s0.rms_sprung_acc_mps2)
        dl_list.append(s0.rms_dynamic_tire_load_n / s0.static_tire_load_n)
    sc = ax.scatter(acc_list, dl_list, c=cs_sweep, cmap="viridis", s=18)
    plt.colorbar(sc, ax=ax, label="Wheel Damping $c_s$ [N·s/m]")
    qc_ref = QuarterCarModel(m_s=135.0, m_u=20.0, k_s=15000.0, c_s=1000.0, k_t=cfg_gc.front_tire.k_vertical, nonlinear=False, speed_mps=6.0)
    s_ref = qc_ref.analytical_l0_iso8608("C")
    qc_c = QuarterCarModel(m_s=135.0, m_u=20.0, k_s=15000.0, c_s=s_ref.c_opt_comfort_ns_per_m, k_t=cfg_gc.front_tire.k_vertical, nonlinear=False, speed_mps=6.0).analytical_l0_iso8608("C")
    qc_rh = QuarterCarModel(m_s=135.0, m_u=20.0, k_s=15000.0, c_s=s_ref.c_opt_road_holding_ns_per_m, k_t=cfg_gc.front_tire.k_vertical, nonlinear=False, speed_mps=6.0).analytical_l0_iso8608("C")
    ax.scatter([qc_c.rms_sprung_acc_mps2], [qc_c.rms_dynamic_tire_load_n / qc_c.static_tire_load_n], marker="*", s=140, color="crimson", label=f"$c_{{opt,comfort}}={s_ref.c_opt_comfort_ns_per_m:.0f}$")
    ax.scatter([qc_rh.rms_sprung_acc_mps2], [qc_rh.rms_dynamic_tire_load_n / qc_rh.static_tire_load_n], marker="^", s=100, color="darkorange", label=f"$c_{{opt,grip}}={s_ref.c_opt_road_holding_ns_per_m:.0f}$")
    ax.set_xlabel("RMS Sprung Vertical Accel $\\sigma_{\\ddot{z}_s}$ [$\\mathrm{m/s^2}$]")
    ax.set_ylabel("Normalized RMS Dynamic Tire Load $\\sigma_{F_z}/F_{z,0}$ [-]")
    ax.set_title("(c) Closed-Form Comfort vs Road-Holding Conflict")
    ax.legend()

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig01_1dof_2dof_frf_and_tradeoff.png")
    plt.close(fig)
    return {"1dof_max_harmonic_frf_rel_error": max_frf_err}


def plot_fig02_halfcar_wheelbase(cfgs: dict[str, VehicleConfig]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.2))
    cfg_ss = cfgs["sightseeing"]
    freqs = np.linspace(0.2, 12.0, 500)

    ax = axes[0]
    for v_kmh in [12.0, 20.0, 30.0]:
        hc = HalfCarPitchModel(cfg_ss, load_fraction=0.5, nonlinear=False, speed_mps=v_kmh / 3.6)
        frf = hc.frequency_response(freqs)
        ax.semilogy(freqs, np.abs(frf["H_theta"]), lw=1.8, label=f"Pitch $|H_{{\\theta/z_r}}|$ @ {v_kmh:.0f} km/h")
    ax.set_xlabel("Temporal Frequency $f$ [Hz]")
    ax.set_ylabel("Pitch Angle / Road Input [rad/m]")
    ax.set_title("(a) Sightseeing Half-Car Wheelbase Filtering ($L = 2.90$ m)")
    ax.legend()

    ax = axes[1]
    hump = generate_speed_hump_profile(height_m=0.06, width_m=0.55)
    for lf, lbl in [(0.0, "Curb Load (0% Payload)"), (0.5, "Half Load (50% Payload)"), (1.0, "Full GVW (100% Payload, +900 kg)")]:
        hc_nl = HalfCarPitchModel(cfg_ss, load_fraction=lf, nonlinear=True, road=hump, speed_mps=5.5)
        res = hc_nl.simulate((0.0, 2.8), dt=0.002, method="RK4_FIXED")
        ax.plot(res.t, res.outputs["pitch_deg"], lw=1.8, label=lbl)
    ax.set_xlabel("Time $t$ [s]")
    ax.set_ylabel("Body Pitch Angle $\\theta$ [deg] (+nose down)")
    ax.set_title("(b) Nonlinear Half-Car Pitch Over 60 mm Speed Hump vs Payload")
    ax.legend()

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig02_halfcar_pitch_wheelbase_filtering.png")
    plt.close(fig)


def plot_fig03_nonlinear_components(cfgs: dict[str, VehicleConfig]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))
    cfg_ss = cfgs["sightseeing"]
    cfg_bb = cfgs["beach_buggy"]

    # (a) Spring + helper + bump stop + leaf hysteresis loop
    ax = axes[0, 0]
    sp = cfg_ss.rear_suspension.spring
    t_cyc = np.linspace(0.0, 2.0 * math.pi, 400)
    d_cyc = 0.088 * np.sin(t_cyc)
    v_cyc = 0.088 * 2.5 * np.cos(t_cyc)
    f_cyc = spring_component_force(d_cyc, v_cyc, sp)
    ax.plot(d_cyc * 1000.0, f_cyc / 1000.0, lw=2.0, color="navy", label="Sightseeing Rear Leaf + Helper + Bump Stop")
    ax.axvline(sp.helper_gap * 1000.0, ls="--", color="teal", lw=1.0, label="Helper spring engagement")
    ax.axvline(sp.jounce_travel * 1000.0, ls=":", color="crimson", lw=1.2, label="Bump-stop engagement")
    ax.set_xlabel("Dynamic Spring Deflection $\\Delta l_s$ [mm]")
    ax.set_ylabel("Dynamic Spring Force [kN]")
    ax.set_title("(a) Nonlinear Multi-Stage Spring & Leaf Hysteresis")
    ax.legend()

    # (b) Asymmetric digressive damper F-v curves across platforms
    ax = axes[0, 1]
    v_grid = np.linspace(-0.7, 0.7, 300)
    for pid in PLATFORMS:
        dp = cfgs[pid].front_suspension.damper
        ax.plot(v_grid, damper_component_force(v_grid, dp), lw=1.8, label=PLATFORM_LABELS[pid])
    ax.axhline(0.0, color="black", lw=0.7)
    ax.axvline(0.0, color="black", lw=0.7)
    ax.set_xlabel("Damper Shaft Velocity $v_d$ [m/s] (+compression, -rebound)")
    ax.set_ylabel("Damper Force $F_d$ [N]")
    ax.set_title("(b) Asymmetric Digressive Blow-Off Damper Characteristics")
    ax.legend()

    # (c) Combined-slip Magic Formula vs Dugoff friction ellipse
    ax = axes[1, 0]
    tp = cfg_ss.front_tire
    kappas = np.linspace(-0.55, 0.55, 250)
    for alpha_deg, col in [(0.0, "tab:blue"), (4.0, "tab:orange"), (10.0, "tab:green")]:
        fx_mf, fy_mf = magic_formula_forces(kappas, math.radians(alpha_deg), 3200.0, tp)
        fx_dg, fy_dg = dugoff_forces(kappas, math.radians(alpha_deg), 3200.0, tp)
        ax.plot(fx_mf, -fy_mf, color=col, lw=2.0, label=f"Magic Formula $\\alpha={alpha_deg:.0f}^\\circ$")
        ax.plot(fx_dg, -fy_dg, color=col, lw=1.3, ls="--", label=f"Dugoff Brush $\\alpha={alpha_deg:.0f}^\\circ$")
    ax.set_xlabel("Longitudinal Force $F_x$ [N]")
    ax.set_ylabel("Cornering Force $|F_y|$ [N]")
    ax.set_title("(c) Combined-Slip Friction Ellipse ($F_z = 3.2$ kN)")
    ax.legend(ncol=2, fontsize=7.5)

    # (d) Soft-ground Bekker-Wong beach buggy drawbar pull & sinkage vs slip & inflation pressure
    ax = axes[1, 1]
    sand = SOIL_PRESETS["dry_sand"]
    slips = np.linspace(0.01, 0.60, 80)
    for p_bar, ls in [(0.35, "-"), (0.75, "--"), (1.50, ":")]:
        t_mod = copy.deepcopy(cfg_bb.rear_tire)
        t_mod.inflation_pressure_bar = p_bar
        dps, z0s = [], []
        mode_tag = ""
        for sr in slips:
            r_sw = evaluate_soft_soil_wheel(2100.0, float(sr), 0.0, t_mod, sand)
            dps.append(r_sw.drawbar_pull_n)
            z0s.append(r_sw.sinkage_m * 1000.0)
            mode_tag = r_sw.mode
        ax.plot(slips * 100.0, dps, lw=2.0, ls=ls, label=f"$p={p_bar:.2f}$ bar ({mode_tag}, $z_0={z0s[0]:.0f}$ mm)")
    ax.axhline(0.0, color="gray", lw=0.8)
    ax.set_xlabel("Wheel Slip Ratio $i_s$ [%]")
    ax.set_ylabel("Net Drawbar Pull $DP = H - R_{tot}$ [N]")
    ax.set_title("(d) Beach Buggy Tire on Dry Sand (Bekker-Wong + Janosi-Hanamoto)")
    ax.legend()

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig03_nonlinear_suspension_tire_soil.png")
    plt.close(fig)


def plot_fig04_7dof_obstacle(cfgs: dict[str, VehicleConfig]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6), sharex=True)
    for pid, col in zip(PLATFORMS, ["tab:blue", "tab:red", "tab:orange", "tab:green"]):
        sim = UnifiedChassisSimulator(cfgs[pid])
        res = sim.simulate_l2_obstacle(load_fraction=0.5, hump_height_m=0.065, hump_width_m=0.55, speed_mps=5.5, asymmetric=True)
        lbl = PLATFORM_LABELS[pid]
        axes[0, 0].plot(res.t, res.outputs["a_s"], lw=1.6, color=col, label=lbl)
        axes[0, 1].plot(res.t, res.outputs["roll_deg"], lw=1.6, color=col, label=lbl)
        axes[1, 0].plot(res.t, res.outputs["jounce_FL"] * 1000.0, lw=1.6, color=col, label=lbl)
        axes[1, 1].plot(res.t, res.outputs["F_z_FL"] / 1000.0, lw=1.6, color=col, label=lbl)

    axes[0, 0].set_ylabel("Sprung CG Accel $\\ddot{z}_s$ [$\\mathrm{m/s^2}$]")
    axes[0, 0].set_title("(a) Body Heave Acceleration (Left-Wheel 65 mm Hump @ 19.8 km/h)")
    axes[0, 0].legend()
    axes[0, 1].set_ylabel("Body Roll Angle $\\phi$ [deg]")
    axes[0, 1].set_title("(b) Induced Asymmetric Roll Angle")
    axes[1, 0].set_ylabel("FL Jounce Deflection [mm]")
    axes[1, 0].set_xlabel("Time $t$ [s]")
    axes[1, 0].set_title("(c) Front-Left Suspension Stroke Utilization")
    axes[1, 1].set_ylabel("FL Normal Tire Force $F_{z,FL}$ [kN]")
    axes[1, 1].set_xlabel("Time $t$ [s]")
    axes[1, 1].set_title("(d) Dynamic Normal Load & Unilateral Lift-Off ($F_z \\geq 0$)")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig04_7dof_asymmetric_obstacle_response.png")
    plt.close(fig)


def plot_fig05_14dof_handling_and_braking(cfgs: dict[str, VehicleConfig]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 7.8))

    # Panels (a)-(c): 14-DOF J-turn across all 4 platforms at laden GVW (load_fraction=1.0)
    for pid, col in zip(PLATFORMS, ["tab:blue", "tab:red", "tab:orange", "tab:green"]):
        sim = UnifiedChassisSimulator(cfgs[pid])
        v_test = min(7.5, 0.85 * cfgs[pid].max_speed_kmh / 3.6)
        res = sim.simulate_l2_jturn(load_fraction=1.0, speed_mps=v_test, max_steer_deg=11.0, t_end=4.0)
        lbl = f"{PLATFORM_LABELS[pid]} ({v_test*3.6:.0f} km/h)"
        axes[0, 0].plot(res.t, res.outputs["yaw_rate_degps"], lw=1.8, color=col, label=lbl)
        axes[0, 1].plot(res.t, res.outputs["roll_deg"], lw=1.8, color=col, label=lbl)
        axes[1, 0].plot(res.t, res.outputs["abs_LTR"], lw=1.8, color=col, label=lbl)

    axes[0, 0].set_xlabel("Time $t$ [s]")
    axes[0, 0].set_ylabel("Yaw Rate $r$ [deg/s]")
    axes[0, 0].set_title("(a) Coupled 14-DOF Laden J-Turn: Yaw Rate Response")
    axes[0, 0].legend(fontsize=7.8)
    axes[0, 1].set_xlabel("Time $t$ [s]")
    axes[0, 1].set_ylabel("Sprung Roll Angle $\\phi$ [deg]")
    axes[0, 1].set_title("(b) Coupled 14-DOF Laden J-Turn: Body Roll")
    axes[1, 0].axhline(0.90, ls="--", color="crimson", lw=1.2, label="Safety Threshold $|LTR|=0.90$")
    axes[1, 0].set_xlabel("Time $t$ [s]")
    axes[1, 0].set_ylabel("Lateral Load Transfer Ratio $|LTR|$ [-]")
    axes[1, 0].set_title("(c) Rollover Proximity ($|LTR| \\to 1$ = Inside Wheel Lift)")
    axes[1, 0].legend(fontsize=7.8)

    # Panel (d): Coupled 14-DOF Straight-Line Emergency Braking Dive & Axle Load Transfer (Sightseeing Vehicle)
    ax = axes[1, 1]
    cfg_ss = cfgs["sightseeing"]
    ctrl_b = DriverControls(brake_torque_total_nm_fn=lambda t: 2400.0 * min(1.0, max(0.0, (t - 0.3) / 0.25)))
    m14_b = FullVehicle14DOFL2(cfg_ss, load_fraction=1.0, controls=ctrl_b)
    rb = m14_b.simulate((0.0, 2.4), x0=m14_b.initial_state(8.0), dt=0.004, method="RK4_FIXED")
    ax.plot(rb.t, (rb.outputs["F_z_FL"] + rb.outputs["F_z_FR"]) / 1000.0, lw=2.0, color="navy", label="Front Axle Load $F_{zf}$ [kN]")
    ax.plot(rb.t, (rb.outputs["F_z_RL"] + rb.outputs["F_z_RR"]) / 1000.0, lw=2.0, color="darkorange", label="Rear Axle Load $F_{zr}$ [kN]")
    ax2 = ax.twinx()
    ax2.plot(rb.t, rb.outputs["pitch_deg"], lw=1.6, ls="--", color="crimson", label="Pitch Dive $\\theta$ [deg]")
    ax2.set_ylabel("Pitch Dive Angle $\\theta$ [deg]", color="crimson")
    ax2.grid(False)
    ax.set_xlabel("Time $t$ [s]")
    ax.set_ylabel("Axle Normal Load [kN]")
    ax.set_title("(d) Sightseeing 14-DOF Braking Dive & Axle Load Transfer")
    ax.legend(loc="center right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig05_14dof_coupled_jturn_and_braking.png")
    plt.close(fig)


def plot_fig06_platforms_and_convergence(cfgs: dict[str, VehicleConfig]) -> dict:
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3))

    # (a) Sprung natural frequency shift from Curb (0%) to Full GVW (100%) across 4 platforms
    ax = axes[0]
    x_idx = np.arange(len(PLATFORMS))
    f_curb, f_gvw = [], []
    ssf_curb, ssf_gvw = [], []
    for pid in PLATFORMS:
        sim = UnifiedChassisSimulator(cfgs[pid])
        e_c = sim.evaluate_l0(load_fraction=0.0)
        e_g = sim.evaluate_l0(load_fraction=1.0)
        f_curb.append(e_c.metrics["f_sprung_rear_hz"])
        f_gvw.append(e_g.metrics["f_sprung_rear_hz"])
        ssf_curb.append(e_c.metrics["ssf_mean"])
        ssf_gvw.append(e_g.metrics["ssf_mean"])

    w = 0.35
    ax.bar(x_idx - 0.5 * w, f_curb, width=w, label="Curb (0% Payload)")
    ax.bar(x_idx + 0.5 * w, f_gvw, width=w, label="Full GVW (100% Payload)")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(["GC", "SS", "BB", "SO"])
    ax.set_ylabel("Rear Sprung Natural Frequency $f_{s,r}$ [Hz]")
    ax.set_title("(a) Payload Sensitivity of Rear Ride Frequency")
    ax.legend()

    # (b) Static Stability Factor SSF at Curb vs Laden GVW
    ax = axes[1]
    ax.bar(x_idx - 0.5 * w, ssf_curb, width=w, color="steelblue", label="Curb SSF")
    ax.bar(x_idx + 0.5 * w, ssf_gvw, width=w, color="indianred", label="Full GVW SSF")
    ax.axhline(0.90, ls="--", color="black", lw=1.1, label="Example Min SSF = 0.90")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(["GC", "SS", "BB", "SO"])
    ax.set_ylabel("Static Stability Factor $T / (2 h_{CG})$ [-]")
    ax.set_title("(b) Rollover Static Stability Factor Across Platforms")
    ax.legend()

    # (c) RK4 Numerical Time-Step Convergence Study on 14-DOF L2 Simulator (inside wheel-spin CFL limit dt <= 0.005 s)
    ax = axes[2]
    cfg_gc = cfgs["golf_cart"]
    ctrl = DriverControls(steer_rad_fn=lambda t: math.radians(3.0) * math.sin(2.0 * math.pi * 0.5 * t), target_speed_mps=5.5)
    m14 = FullVehicle14DOFL2(cfg_gc, load_fraction=0.5, controls=ctrl)
    x0 = m14.initial_state(5.5)
    ref = m14.simulate((0.0, 1.0), x0=x0, dt=0.000125, method="RK4_FIXED").states[-1]

    dts = [0.004, 0.002, 0.001, 0.0005]
    errs = []
    for dt in dts:
        st = m14.simulate((0.0, 1.0), x0=x0, dt=dt, method="RK4_FIXED").states[-1]
        errs.append(float(np.linalg.norm(st - ref)))

    ax.loglog(dts, errs, "o-", lw=2.0, color="darkgreen", label="14-DOF L2 State L2-Error")
    ref_line = [errs[0] * ((d / dts[0]) ** 4) for d in dts]
    ax.loglog(dts, ref_line, "--", color="gray", label="$O(\\Delta t^4)$ reference slope")
    ax.set_xlabel("Integration Step Size $\\Delta t$ [s]")
    ax.set_ylabel("$\\|\\mathbf{x}(T; \\Delta t) - \\mathbf{x}_{ref}(T)\\|_2$")
    ax.set_title("(c) 14-DOF Coupled L2 Solver Convergence")
    ax.legend()

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig06_four_platforms_load_and_convergence.png")
    plt.close(fig)

    order_est = math.log(errs[1] / errs[2]) / math.log(dts[1] / dts[2])
    return {"dts": dts, "l2_errors": errs, "observed_rk4_order": order_est}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    setup_style()

    cfgs = {pid: VehicleConfig.from_yaml(PLATFORM_DIR / f"{pid}.yaml") for pid in PLATFORMS}

    # Generate all 6 figure panels
    m_fig1 = plot_fig01_1dof_2dof(cfgs)
    plot_fig02_halfcar_wheelbase(cfgs)
    plot_fig03_nonlinear_components(cfgs)
    plot_fig04_7dof_obstacle(cfgs)
    plot_fig05_14dof_handling_and_braking(cfgs)
    m_conv = plot_fig06_platforms_and_convergence(cfgs)

    # Multi-fidelity benchmark table across all 4 platforms and 2 load cases (curb=0.0, full=1.0)
    rows = []
    timings_ms: dict[str, dict[str, float]] = {}
    for pid in PLATFORMS:
        sim = UnifiedChassisSimulator(cfgs[pid])
        timings_ms[pid] = {}
        for lf in (0.0, 0.5, 1.0):
            t0 = time.perf_counter()
            e0 = sim.evaluate_l0(load_fraction=lf)
            t_l0 = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            e1 = sim.evaluate_l1(load_fraction=lf)
            t_l1 = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            e2 = sim.evaluate_l2_suite(load_fraction=lf)
            t_l2 = (time.perf_counter() - t0) * 1000.0

            if lf == 0.5:
                timings_ms[pid] = {"L0_ms": round(t_l0, 3), "L1_ms": round(t_l1, 2), "L2_suite_ms": round(t_l2, 1)}

            rows.append(
                {
                    "platform_id": pid,
                    "load_fraction": lf,
                    "provenance_L0": e0.provenance.value,
                    "provenance_L1": e1.provenance.value,
                    "provenance_L2": e2.provenance.value,
                    "L0_f_front_hz": round(e0.metrics["f_sprung_front_hz"], 3),
                    "L0_f_rear_hz": round(e0.metrics["f_sprung_rear_hz"], 3),
                    "L0_dynamic_index": round(e0.metrics["dynamic_index"], 3),
                    "L0_ssf_mean": round(e0.metrics["ssf_mean"], 3),
                    "L0_roll_grad_deg_per_g": round(e0.metrics["roll_gradient_deg_per_g"], 3),
                    "L0_understeer_deg_per_g": round(e0.metrics["understeer_deg_per_g"], 3),
                    "L1_rms_cg_acc_mps2": round(e1.metrics["rms_cg_acc_mps2"], 4),
                    "L2_rms_cg_acc_mps2": round(e2.metrics["rms_cg_acc_mps2"], 4),
                    "L2_hump_peak_acc_mps2": round(e2.metrics["hump_peak_acc_mps2"], 3),
                    "L2_hump_peak_jounce_mm": round(e2.metrics["hump_peak_jounce_mm"], 2),
                    "L2_jturn_peak_ltr": round(e2.metrics["jturn_peak_ltr"], 3),
                    "L2_jturn_peak_roll_deg": round(e2.metrics["jturn_peak_roll_deg"], 3),
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "platform_fidelity_summary.csv", index=False)

    # Exact verification gate metrics summary
    qc_v = QuarterCarModel(m_s=150.0, m_u=22.0, k_s=18000.0, c_s=1100.0, k_t=95000.0, c_t=0.0, nonlinear=False, speed_mps=6.5)
    l0_v = qc_v.analytical_l0_iso8608("C")
    ly_v = qc_v.lyapunov_covariance_iso8608("C")

    report = {
        "phase": 2,
        "provenance_note": "All outputs are physics simulations (SIM-L0, SIM-L1, SIM-L2) using ASSUMED placeholder platform parameters. Zero physical test data.",
        "verification_gates": {
            "1dof_max_frf_rel_error": m_fig1["1dof_max_harmonic_frf_rel_error"],
            "2dof_gobbi_mastinu_vs_lyapunov_acc_abs_err": abs(l0_v.rms_sprung_acc_mps2 - ly_v["rms_sprung_acc_mps2"]),
            "2dof_gobbi_mastinu_vs_lyapunov_tire_abs_err": abs(l0_v.rms_tire_deflection_m - ly_v["rms_tire_deflection_m"]),
            "14dof_rk4_convergence": m_conv,
        },
        "runtime_ms_at_half_load": timings_ms,
        "figures_generated": sorted(p.name for p in FIG_DIR.glob("*.png")),
    }
    (OUT_DIR / "verification_metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
