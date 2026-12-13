"""Phase 3 Experimental Study: Baseline Audit, Objective Conflict Matrices, & Initial Sobol' Pareto Exploration.

Runs:
  1. Multi-load L1 & L2 performance and safety-constraint audit across all 4 baseline vehicle platforms
  2. 256-design scrambled-Sobol' design-space sweep per platform (1024 multi-load chassis designs total!)
     using the fast L1 spectral/analytical evaluator to quantify feasible fractions, pairwise Spearman
     objective conflicts, 6-objective Pareto fronts, hypervolumes, and Utopia/Knee/TOPSIS compromise designs
  3. L2 nonlinear cross-check on the baseline vs. Utopia-Chebyshev compromise candidate for each platform!

Outputs written to results/phase3/:
  - baseline_audit.csv
  - pareto_compromise_l2_check.csv
  - phase3_summary.json
  - figures/fig01_iso2631_weighting_and_seat_amplification.png
  - figures/fig02_baseline_constraint_and_target_audit.png
  - figures/fig03_objective_conflict_heatmaps.png
  - figures/fig04_pareto_fronts_and_compromise_selection.png
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import qmc

from lsvchassis.doe.design import perturb_config
from lsvchassis.dynamics import FullVehicle7DOFVertical, VehicleConfig, iso8608_psd_temporal
from lsvchassis.metrics import (
    CONSTRAINT_NAMES,
    OBJECTIVE_NAMES,
    SCENARIO_PROFILES,
    ChassisPerformanceEvaluator,
    compute_objective_conflict_matrix,
    hypervolume,
    iso2631_weighting_gain,
    non_dominated_sort,
    select_compromise_designs,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PLATFORM_DIR = REPO_ROOT / "configs" / "platforms"
OUT_DIR = REPO_ROOT / "results" / "phase3"
FIG_DIR = OUT_DIR / "figures"

PLATFORMS = ["golf_cart", "sightseeing", "beach_buggy", "offroad_single"]
PLATFORM_LABELS = {
    "golf_cart": "Golf Cart (GC)",
    "sightseeing": "Sightseeing (SS)",
    "beach_buggy": "Beach Buggy (BB)",
    "offroad_single": "Single-Seat Off-Road (SO)",
}
SHORT_OBJ = ["$J_1$ Ride $W_k$", "$J_2$ Att/Shock", "$J_3$ Tire DLC", "$J_4$ Handling", "$J_5$ Energy/Mob", "$J_6$ Cost ($)"]
SHORT_CON = ["C1 Travel", "C2 LiftOff", "C3 SSF", "C4 LTR", "C5 Brake", "C6 Clear.", "C7 MR", "C8 DLC", "C9 Freq"]


def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 180,
            "font.size": 9.2,
            "axes.titlesize": 10.2,
            "axes.labelsize": 9.2,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "legend.fontsize": 8.0,
        }
    )


def plot_fig01_iso2631_and_seat(cfgs: dict[str, VehicleConfig]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3))

    # (a) ISO 2631-1 W_k, W_d, W_e magnitude curves vs standard Table 3 points
    ax = axes[0]
    f = np.logspace(-1, 2, 500)
    ax.semilogx(f, iso2631_weighting_gain(f, "Wk"), lw=2.1, label="ISO 2631-1 $W_k$ (vertical $z$)")
    ax.semilogx(f, iso2631_weighting_gain(f, "Wd"), lw=1.8, ls="--", label="ISO 2631-1 $W_d$ (horizontal $x,y$)")
    ax.semilogx(f, iso2631_weighting_gain(f, "We"), lw=1.8, ls="-.", label="ISO 2631-1 $W_e$ (rotational $\\theta,\\phi$)")
    ref_f = [0.5, 1.0, 2.0, 4.0, 5.0, 6.3, 8.0, 12.5, 16.0, 31.5, 63.0]
    ref_w = [0.418, 0.482, 0.531, 0.967, 1.039, 1.054, 1.036, 0.902, 0.768, 0.405, 0.186]
    ax.scatter(ref_f, ref_w, color="crimson", s=30, zorder=5, label="ISO 2631-1 Table 3 Reference")
    ax.axvspan(4.0, 8.0, color="gold", alpha=0.18, label="Human vertical resonance (4–8 Hz)")
    ax.set_xlabel("Frequency $f$ [Hz]")
    ax.set_ylabel("Weighting Gain $|W(f)|$ [-]")
    ax.set_title("(a) Exact ISO 2631-1 Frequency-Weighting Filters")
    ax.legend()

    # (b) Sightseeing 11-Seat Shuttle: CG vs Rear-Row Passenger Seat Vertical Acceleration PSD
    ax = axes[1]
    cfg_ss = cfgs["sightseeing"]
    prof_ss = SCENARIO_PROFILES["sightseeing"]
    v = prof_ss.cruise_speed_fraction * cfg_ss.max_speed_kmh / 3.6
    m7 = FullVehicle7DOFVertical(cfg_ss, load_fraction=0.5, nonlinear=False, speed_mps=v)
    f_psd = np.linspace(0.3, 25.0, 400)
    w = 2.0 * np.pi * f_psd
    gz = iso8608_psd_temporal(f_psd, v, road_class="B")
    H = m7.frequency_response_matrix(f_psd)
    coh = np.exp(-0.8 * np.pi * (f_psd / v) * cfg_ss.track_front)
    delay = np.exp(-1j * w * (cfg_ss.wheelbase / v))
    c_seat = np.array([1.0, -prof_ss.worst_seat_x_from_cg_m, prof_ss.worst_seat_y_from_cg_m, 0, 0, 0, 0], dtype=float)

    psd_cg = np.zeros_like(f_psd)
    psd_seat = np.zeros_like(f_psd)
    for k in range(len(f_psd)):
        c_lr = coh[k]
        d = delay[k]
        dc = np.conj(d)
        Sr = np.array([[1, c_lr, dc, c_lr*dc], [c_lr, 1, c_lr*dc, dc], [d, c_lr*d, 1, c_lr], [c_lr*d, d, c_lr, 1]], dtype=complex) * gz[k]
        Sq = H[k] @ Sr @ H[k].conj().T
        psd_cg[k] = (w[k] ** 4) * np.real(Sq[0, 0])
        psd_seat[k] = (w[k] ** 4) * np.real(c_seat @ Sq @ c_seat)

    wk2 = iso2631_weighting_gain(f_psd, "Wk") ** 2
    ax.semilogy(f_psd, psd_cg, lw=1.7, color="steelblue", label="Sprung CG Unweighted PSD")
    ax.semilogy(f_psd, psd_seat, lw=1.9, color="crimson", label="Rear-Row Seat ($x=-1.25$ m) Unweighted PSD")
    ax.semilogy(f_psd, psd_seat * wk2, lw=1.9, ls="--", color="darkred", label="Rear-Row Seat $W_k$-Weighted PSD")
    ax.set_xlabel("Frequency $f$ [Hz]")
    ax.set_ylabel("Acceleration PSD [$\\mathrm{(m/s^2)^2 / Hz}$]")
    ax.set_title("(b) Sightseeing Vehicle Pitch-Amplified Rear-Row Discomfort")
    ax.legend()

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig01_iso2631_weighting_and_seat_amplification.png")
    plt.close(fig)


def plot_fig02_constraint_audit(l2_reports: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.4))

    # (a) Constraint margins g_j <= 0 across the 4 baseline platforms (L2 full evaluation)
    ax = axes[0]
    mat = np.vstack([l2_reports[pid].constraints for pid in PLATFORMS])  # (4, 9)
    x = np.arange(len(SHORT_CON))
    width = 0.20
    colors = ["tab:blue", "tab:red", "tab:orange", "tab:green"]
    for idx, pid in enumerate(PLATFORMS):
        ax.bar(x + (idx - 1.5) * width, mat[idx], width=width, color=colors[idx], label=PLATFORM_LABELS[pid])
    ax.axhline(0.0, color="black", lw=1.2, ls="--", label="Feasibility boundary $g_j = 0$")
    ax.set_xticks(x)
    ax.set_xticklabels(SHORT_CON, rotation=28, ha="right")
    ax.set_ylabel("Normalized Worst-Case Margin $g_j(\\mathbf{x})$ ($\\leq 0$ feasible)")
    ax.set_title("(a) Baseline L2 Worst-Case Safety Constraint Audit")
    ax.legend(fontsize=7.8)

    # (b) Baseline performance relative to scenario targets (ratio = actual / target; <= 1.0 meets target)
    ax = axes[1]
    t_keys = [
        ("iso2631_wk_seat_rms_mps2", "Ride $W_k$"),
        ("obstacle_peak_seat_acc_mps2", "Impact Peak"),
        ("dynamic_load_coeff_max", "Tire DLC"),
        ("peak_dynamic_ltr", "Rollover LTR"),
        ("energy_wh_per_km", "Energy Wh/km"),
        ("total_chassis_bom_cost_usd", "BOM Cost"),
    ]
    xk = np.arange(len(t_keys))
    for idx, pid in enumerate(PLATFORMS):
        rep = l2_reports[pid]
        targs = SCENARIO_PROFILES[pid].targets
        ratios = [rep.summary_metrics[k] / targs[k] for k, _ in t_keys]
        ax.bar(xk + (idx - 1.5) * width, ratios, width=width, color=colors[idx], label=PLATFORM_LABELS[pid])
    ax.axhline(1.0, color="crimson", lw=1.2, ls="--", label="Target threshold = 1.0")
    ax.set_xticks(xk)
    ax.set_xticklabels([lbl for _, lbl in t_keys], rotation=18, ha="right")
    ax.set_ylabel("Actual / Target Ratio ($\\leq 1.0$ meets target)")
    ax.set_title("(b) Baseline L2 Metrics Normalized by Scenario Targets")
    ax.legend(fontsize=7.8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig02_baseline_constraint_and_target_audit.png")
    plt.close(fig)


def plot_fig03_conflict_heatmaps(sweep_data: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 9.8))
    for ax, pid in zip(axes.flat, PLATFORMS):
        F_pareto = sweep_data[pid]["F_pareto"]
        cm = compute_objective_conflict_matrix(F_pareto, SHORT_OBJ)
        corr = cm["spearman_corr"]
        im = ax.imshow(corr, cmap="coolwarm", vmin=-1.0, vmax=1.0)
        ax.set_xticks(range(6))
        ax.set_yticks(range(6))
        ax.set_xticklabels(SHORT_OBJ, rotation=32, ha="right", fontsize=8.2)
        ax.set_yticklabels(SHORT_OBJ, fontsize=8.2)
        for i in range(6):
            for j in range(6):
                ax.text(j, i, f"{corr[i, j]:+.2f}", ha="center", va="center", fontsize=7.6, color="black")
        ax.set_title(f"{PLATFORM_LABELS[pid]} Pareto-Set Spearman $\\rho$ ($N_P={len(F_pareto)}$)")
    fig.subplots_adjust(right=0.88, hspace=0.38, wspace=0.32)
    cbar_ax = fig.add_axes([0.90, 0.16, 0.022, 0.68])
    fig.colorbar(im, cax=cbar_ax, label="Spearman Rank Correlation $\\rho$ ($<0$ = Pareto Antagonism)")
    fig.savefig(FIG_DIR / "fig03_objective_conflict_heatmaps.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig04_pareto_and_mcdm(sweep_data: dict, base_l1: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.4))

    # (a) Golf Cart 2D projection: Ride Comfort J1 vs Attitude/Obstacle Shock & Roll J2 colored by Cost J6
    ax = axes[0, 0]
    d_gc = sweep_data["golf_cart"]
    Fp = d_gc["F_pareto"]
    Fall = d_gc["F_feasible"]
    sel = d_gc["selection"]
    ax.scatter(Fall[:, 0], Fall[:, 1], color="lightgray", s=16, alpha=0.6, label="Feasible Sobol' designs")
    sc = ax.scatter(Fp[:, 0], Fp[:, 1], c=Fp[:, 5], cmap="viridis", s=34, label="6D Pareto-optimal set")
    plt.colorbar(sc, ax=ax, label="Chassis BOM Cost $J_6$ [$]")
    b_gc = base_l1["golf_cart"].objectives
    ax.scatter([b_gc[0]], [b_gc[1]], marker="X", s=110, color="black", label="Baseline (infeasible/unoptimized)")
    ax.scatter([Fp[sel.utopia_chebyshev_idx, 0]], [Fp[sel.utopia_chebyshev_idx, 1]], marker="*", s=160, color="crimson", label="Utopia-Chebyshev Compromise")
    ax.scatter([Fp[sel.knee_point_idx, 0]], [Fp[sel.knee_point_idx, 1]], marker="D", s=75, color="darkorange", label="Knee-Point Design")
    ax.set_xlabel("$J_1$: Seat $W_k$-Weighted Ride Accel [$\\mathrm{m/s^2}$]")
    ax.set_ylabel("$J_2$: Attitude & Impact Composite Score")
    ax.set_title("(a) Golf Cart Feasible & Pareto Set ($J_1$ vs $J_2$)")
    ax.legend(fontsize=7.4)

    # (b) Sightseeing Vehicle 2D projection: Ride Comfort J1 vs Handling/Rollover Stability J4
    ax = axes[0, 1]
    d_ss = sweep_data["sightseeing"]
    Fp_s = d_ss["F_pareto"]
    Fall_s = d_ss["F_feasible"]
    sel_s = d_ss["selection"]
    ax.scatter(Fall_s[:, 0], Fall_s[:, 3], color="lightgray", s=16, alpha=0.6, label="Feasible Sobol' designs")
    sc2 = ax.scatter(Fp_s[:, 0], Fp_s[:, 3], c=Fp_s[:, 1], cmap="plasma", s=34, label="6D Pareto-optimal set")
    plt.colorbar(sc2, ax=ax, label="$J_2$: Attitude & Impact Score")
    b_ss = base_l1["sightseeing"].objectives
    ax.scatter([b_ss[0]], [b_ss[3]], marker="X", s=110, color="black", label="Baseline")
    ax.scatter([Fp_s[sel_s.utopia_chebyshev_idx, 0]], [Fp_s[sel_s.utopia_chebyshev_idx, 3]], marker="*", s=160, color="crimson", label="Utopia-Chebyshev")
    ax.set_xlabel("$J_1$: Rear-Seat $W_k$-Weighted Ride Accel [$\\mathrm{m/s^2}$]")
    ax.set_ylabel("$J_4$: Handling & Understeer Penalty")
    ax.set_title("(b) Sightseeing Shuttle ($J_1$ Ride vs $J_4$ Handling)")
    ax.legend(fontsize=7.4)

    # (c) Beach Buggy: Ride/Impact J2 vs Soft-Sand Energy/Mobility Score J5
    ax = axes[1, 0]
    d_bb = sweep_data["beach_buggy"]
    Fp_b = d_bb["F_pareto"]
    Fall_b = d_bb["F_feasible"]
    sel_b = d_bb["selection"]
    ax.scatter(Fall_b[:, 4], Fall_b[:, 0], color="lightgray", s=16, alpha=0.6, label="Feasible Sobol' designs")
    sc3 = ax.scatter(Fp_b[:, 4], Fp_b[:, 0], c=Fp_b[:, 2], cmap="cividis", s=34, label="6D Pareto-optimal set")
    plt.colorbar(sc3, ax=ax, label="$J_3$: Dynamic Tire Load Coeff.")
    b_bb = base_l1["beach_buggy"].objectives
    ax.scatter([b_bb[4]], [b_bb[0]], marker="X", s=110, color="black", label="Baseline")
    ax.scatter([Fp_b[sel_b.utopia_chebyshev_idx, 4]], [Fp_b[sel_b.utopia_chebyshev_idx, 0]], marker="*", s=160, color="crimson", label="Utopia-Chebyshev")
    ax.set_xlabel("$J_5$: Sand Energy - Mobility Composite [Wh/km - $80\\cdot DP/W$]")
    ax.set_ylabel("$J_1$: Seat $W_k$-Weighted Ride Accel [$\\mathrm{m/s^2}$]")
    ax.set_title("(c) Beach Buggy Sand Mobility vs Ride Comfort")
    ax.legend(fontsize=7.4)

    # (d) Parallel coordinates across all 6 normalized objectives for Single-Seat Off-Road Pareto set
    ax = axes[1, 1]
    d_so = sweep_data["offroad_single"]
    Fp_o = d_so["F_pareto"]
    sel_o = d_so["selection"]
    lo, hi = sel_o.utopia_point, sel_o.nadir_point
    norm_o = (Fp_o - lo) / np.maximum(hi - lo, 1e-12)
    xs = np.arange(6)
    for row in norm_o:
        ax.plot(xs, row, color="steelblue", alpha=0.22, lw=1.0)
    ax.plot(xs, norm_o[sel_o.utopia_chebyshev_idx], "o-", color="crimson", lw=2.3, label="Utopia-Chebyshev")
    ax.plot(xs, norm_o[sel_o.knee_point_idx], "s--", color="darkorange", lw=2.0, label="Knee-Point")
    ax.plot(xs, norm_o[sel_o.topsis_idx], "^:", color="darkgreen", lw=2.0, label="TOPSIS Rank #1")
    ax.set_xticks(xs)
    ax.set_xticklabels(SHORT_OBJ, rotation=20, ha="right")
    ax.set_ylabel("Normalized Objective ($0=$ Utopia, $1=$ Nadir)")
    ax.set_title("(d) Single-Seat Off-Road 6-Objective Parallel Coordinates")
    ax.legend(fontsize=7.8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig04_pareto_fronts_and_compromise_selection.png")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    setup_style()

    cfgs = {pid: VehicleConfig.from_yaml(PLATFORM_DIR / f"{pid}.yaml") for pid in PLATFORMS}
    base_l1 = {}
    base_l2 = {}
    audit_rows = []

    for pid in PLATFORMS:
        ev = ChassisPerformanceEvaluator.for_config(cfgs[pid])
        r1 = ev.evaluate_l1(cfgs[pid])
        r2 = ev.evaluate_l2(cfgs[pid], seed=42)
        base_l1[pid] = r1
        base_l2[pid] = r2
        for fid, rep in (("L1", r1), ("L2", r2)):
            row = {"platform_id": pid, "fidelity": fid, "provenance": rep.provenance.value}
            for k, name in enumerate(OBJECTIVE_NAMES):
                row[name] = round(float(rep.objectives[k]), 4)
            for j, cname in enumerate(CONSTRAINT_NAMES):
                row[cname] = round(float(rep.constraints[j]), 4)
            row.update({k: round(float(v), 4) for k, v in rep.summary_metrics.items()})
            audit_rows.append(row)

    pd.DataFrame(audit_rows).to_csv(OUT_DIR / "baseline_audit.csv", index=False)

    # Run 256-sample scrambled Sobol' exploration per platform (L1 multi-load evaluator)
    n_sobol = 256
    sweep_data = {}
    l2_comp_rows = []
    summary_json = {
        "phase": 3,
        "provenance_note": "SIM-L1 and SIM-L2 evaluations on ASSUMED placeholder baselines & parametric BOM costs. Zero physical test data.",
        "sobol_samples_per_platform": n_sobol,
        "platforms": {},
    }

    for p_idx, pid in enumerate(PLATFORMS):
        ev = ChassisPerformanceEvaluator.for_config(cfgs[pid])
        sampler = qmc.Sobol(d=12, scramble=True, seed=100 + p_idx)
        U = sampler.random(n_sobol)

        F_all = np.zeros((n_sobol, 6))
        CV_all = np.zeros(n_sobol)
        configs_list = []
        for i in range(n_sobol):
            c_i = perturb_config(cfgs[pid], U[i])
            rep_i = ev.evaluate_l1(c_i)
            F_all[i] = rep_i.objectives
            CV_all[i] = rep_i.total_constraint_violation
            configs_list.append(c_i)

        feas_mask = CV_all <= 1e-9
        F_feas = F_all[feas_mask]
        fronts, _ = non_dominated_sort(F_all, CV_all)
        f0_idx = fronts[0]
        # Keep strictly feasible members in Pareto front if at least 3 feasible designs exist
        f0_feas = [i for i in f0_idx if feas_mask[i]]
        pareto_indices = np.array(f0_feas if len(f0_feas) >= 3 else f0_idx, dtype=int)
        F_pareto = F_all[pareto_indices]

        weights = SCENARIO_PROFILES[pid].compromise_weights
        sel = select_compromise_designs(F_pareto, weights=weights)
        ref_pt = np.max(F_all, axis=0) * 1.05 + 1e-3
        hv = hypervolume(F_pareto, ref_pt, qmc_samples=32768, seed=777)

        # Verify selected Utopia-Chebyshev compromise design on Full Nonlinear L2!
        best_cfg = configs_list[int(pareto_indices[sel.utopia_chebyshev_idx])]
        r2_comp = ev.evaluate_l2(best_cfg, seed=42)
        r2_base = base_l2[pid]

        l2_comp_rows.append(
            {
                "platform_id": pid,
                "design": "baseline_L2",
                "feasible": r2_base.is_feasible,
                "CV": round(r2_base.total_constraint_violation, 4),
                **{OBJECTIVE_NAMES[k]: round(float(r2_base.objectives[k]), 4) for k in range(6)},
            }
        )
        l2_comp_rows.append(
            {
                "platform_id": pid,
                "design": "sobol_utopia_compromise_L2",
                "feasible": r2_comp.is_feasible,
                "CV": round(r2_comp.total_constraint_violation, 4),
                **{OBJECTIVE_NAMES[k]: round(float(r2_comp.objectives[k]), 4) for k in range(6)},
            }
        )

        cm = compute_objective_conflict_matrix(F_pareto, OBJECTIVE_NAMES)
        sweep_data[pid] = {
            "F_all": F_all,
            "F_feasible": F_feas if len(F_feas) > 0 else F_pareto,
            "F_pareto": F_pareto,
            "selection": sel,
            "conflict": cm,
        }
        summary_json["platforms"][pid] = {
            "baseline_L2_feasible": r2_base.is_feasible,
            "baseline_L2_CV": round(r2_base.total_constraint_violation, 4),
            "sobol_feasible_count": int(np.sum(feas_mask)),
            "sobol_feasible_fraction": round(float(np.mean(feas_mask)), 4),
            "pareto_front_size": int(len(F_pareto)),
            "pareto_hypervolume": round(hv, 4),
            "compromise_L2_feasible": r2_comp.is_feasible,
            "compromise_L2_CV": round(r2_comp.total_constraint_violation, 4),
            "top_antagonistic_pairs": [
                {
                    "pair": f"{OBJECTIVE_NAMES[i]} vs {OBJECTIVE_NAMES[j]}",
                    "spearman_rho": round(float(cm["spearman_corr"][i, j]), 3),
                }
                for i in range(6)
                for j in range(i + 1, 6)
                if cm["spearman_corr"][i, j] < -0.20
            ],
        }

    pd.DataFrame(l2_comp_rows).to_csv(OUT_DIR / "pareto_compromise_l2_check.csv", index=False)

    plot_fig01_iso2631_and_seat(cfgs)
    plot_fig02_constraint_audit(base_l2)
    plot_fig03_conflict_heatmaps(sweep_data)
    plot_fig04_pareto_and_mcdm(sweep_data, base_l1)

    summary_json["figures_generated"] = sorted(p.name for p in FIG_DIR.glob("*.png"))
    (OUT_DIR / "phase3_summary.json").write_text(json.dumps(summary_json, indent=2))
    print(json.dumps(summary_json, indent=2))


if __name__ == "__main__":
    main()
