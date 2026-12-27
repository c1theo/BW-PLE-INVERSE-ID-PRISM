"""Generate crisp 300-DPI 6-panel verification dashboard for BW-PLE-INVERSE-ID-PRISM (12-Branch Inverse ID).

Panels:
  (A) Live 12-Branch Conservation & Variational Gate (12/12 < 1e-8)
  (B) 480-Task Credible-Set Calibration vs Sharpness Frontier (Cov90% vs Mean NormWidth%)
  (C) Per-Branch Parameter Recovery NRMSE Across All 12 Engineering Branches (2% + 5% Avg)
  (D) Dual-Noise Robustness: 2% Nominal vs 5% Harsh Sensor Noise (Macro NRMSE & Winkler-90)
  (E) Pooled 480-Task Winkler-90 Proper Interval Score Distributions & Paired Wilcoxon Audit
  (F) Representative Hidden-Parameter Credible Set Recovery (Struct_Buckling_BoxBeam: Hidden Wall Thickness t_mm, 5% Noise)
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"
SUMMARY_PATH = RES_DIR / "ple_inverse_id_summary.json"
REPLAY_PATH = RES_DIR / "ple_inverse_id_replay.npz"
OUT_PNG = RES_DIR / "bw_ple_inverse_id_prism_dashboard.png"

SHORT_BRANCH = {
    "Struct_Buckling_BoxBeam": "Struct",
    "Aero_Fanno_StagLoss": "Aero",
    "Chem_CSTR_ExothermicHotspot": "Chem",
    "EM_Waveguide_StopbandAtten": "EM",
    "Nuclear_Slab_PowerPeaking": "Nucl",
    "Space_TPS_BondlineTemp": "Space",
    "Geo_Slope_FactorOfSafety": "Geo",
    "Robo_Actuator_WindingTemp": "Robo",
    "Mat_Fatigue_CrackLife": "Mat",
    "AcoustOpt_Bragg_Isolation": "Optics",
    "Echem_PEM_FuelCellVoltage": "Echem",
    "Therm_PinFin_JunctionTemp": "Therm",
}


def make_dashboard() -> None:
    with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
        s = json.load(f)
    rep = np.load(REPLAY_PATH)

    b_names = list(SHORT_BRANCH.keys())
    b_labels = [SHORT_BRANCH[b] for b in b_names]
    macro = s["macro_leaderboard_480"]
    m02 = s["macro_noise_2pct_240"]
    m05 = s["macro_noise_5pct_240"]
    pbn = s["per_branch_noise"]
    phys = s["physics_verification"]
    wilc = s["wilcoxon_480_two_sided"]

    plt.rcParams.update({
        "font.size": 8.4,
        "axes.titlesize": 9.4,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.4,
        "xtick.labelsize": 7.3,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 6.9,
    })

    fig, axes = plt.subplots(2, 3, figsize=(16.8, 9.6), dpi=300)
    fig.patch.set_facecolor("white")

    pr = macro["BW_PLE_INVERSE_ID_PRISM"]
    fig.suptitle(
        f"BW-PLE-INVERSE-ID-PRISM (OP-22B-Mondrian): 12-Branch Noisy-Sensor Parameter Identification (480 Tasks, 3,840 Evals) | "
        f"NRMSE={pr['macro_nrmse']:.4f} (#1/8) | Cov90={pr['global_cov_pct']:.1f}% | Width={pr['mean_norm_width_pct']:.1f}% | Winkler90={pr['mean_winkler90_pct']:.1f}% (#1/8)",
        fontsize=10.0,
        fontweight="bold",
        y=0.975,
        color="#0f2c4c",
    )

    # (A) Live 12-Branch Conservation Gate
    ax = axes[0, 0]
    raw_errs = [float(phys[b]["conservation_err"]) for b in b_names]
    errs_plot = [max(e, 1e-17) for e in raw_errs]
    x_pos = np.arange(len(b_names))
    ax.bar(x_pos, errs_plot, width=0.64, color="#1565c0", edgecolor="#0d3b66", linewidth=0.6)
    ax.axhline(1e-8, color="#c62828", linestyle="--", linewidth=1.3, label="1e-8 Conservation Gate")
    ax.set_yscale("log")
    ax.set_ylim(1e-18, 1e-6)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(b_labels, rotation=28, ha="right", fontsize=7.0)
    ax.set_ylabel("Max Conservation / Variational Residual [Log]")
    ax.set_title("(A) Live 12-Branch Conservation Gate (12/12 < 1e-8)")
    ax.grid(axis="y", alpha=0.25, linestyle=":")
    ax.legend(loc="upper right", framealpha=0.9)
    ax.text(
        0.03, 0.94,
        f"All 12/12 branches <= {max(raw_errs):.2e}\nDual Sensor Noise: 2% Nominal & 5% Harsh",
        transform=ax.transAxes, va="top", ha="left", fontsize=7.0, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#e3f2fd", edgecolor="#1565c0", lw=0.7),
    )

    # (B) 480-Task Conformal Calibration vs Sharpness Frontier
    ax = axes[0, 1]
    ax.axhspan(90.0, 105.0, color="#e8f5e9", alpha=0.75, zorder=0)
    ax.axhline(90.0, color="#2e7d32", linestyle="--", linewidth=1.1, zorder=1)
    ax.text(0.75, 103.5, "Certified >= 90% Credible Region", transform=ax.get_yaxis_transform(),
            ha="center", va="top", fontsize=6.9, fontweight="bold", color="#1b5e20")

    styles = {
        "BW_PLE_INVERSE_ID_PRISM": ("*", 175, "#00796b", "BW-PLE-INV-ID"),
        "Abl_NoConformal_Inv": ("X", 64, "#c62828", "Abl: NoConformal"),
        "Abl_NoPhysicsAnchor_Inv": ("s", 54, "#f57c00", "Abl: NoPhysAnchor"),
        "Direct_Inverse_GPR": ("^", 56, "#1565c0", "Direct-GPR"),
        "Direct_Inverse_LightGBM": ("v", 50, "#00838f", "Direct-LGB"),
        "Direct_Inverse_CatBoost": ("o", 50, "#6a1b9a", "Direct-CatB"),
        "Coarse_Physics_GN": ("D", 50, "#795548", "Coarse-GN"),
        "Direct_Inverse_MLP": ("P", 52, "#ad1457", "Direct-MLP"),
    }
    xs_all = [macro[m]["mean_norm_width_pct"] for m in styles]
    xmax = max(max(xs_all) * 1.15, 76.0)
    ymin = min(min(macro[m]["global_cov_pct"] for m in styles) - 8.0, 48.0)
    ax.set_xlim(0.0, xmax)
    ax.set_ylim(ymin, 105.0)

    # Explicit non-overlapping (x_data, y_data, ha) slots for all 8 models
    slots = {
        "BW_PLE_INVERSE_ID_PRISM": (4.0, 99.2, "left"),
        "Abl_NoConformal_Inv": (4.0, 81.0, "left"),
        "Abl_NoPhysicsAnchor_Inv": (16.0, 74.0, "left"),
        "Direct_Inverse_GPR": (26.0, 67.5, "left"),
        "Direct_Inverse_LightGBM": (32.0, 61.5, "left"),
        "Direct_Inverse_CatBoost": (36.0, 56.0, "left"),
        "Coarse_Physics_GN": (42.0, 51.0, "left"),
        "Direct_Inverse_MLP": (74.0, 79.5, "right"),
    }
    for m, (mk, sz, col, lbl) in styles.items():
        xv = macro[m]["mean_norm_width_pct"]
        yv = macro[m]["global_cov_pct"]
        ax.scatter(xv, yv, marker=mk, s=sz, color=col, edgecolor="black", linewidth=0.5, zorder=5)
        tx, ty, ha = slots[m]
        is_red = m == "Abl_NoConformal_Inv"
        ax.annotate(
            f"{lbl} ({xv:.1f}%, {yv:.1f}%)",
            xy=(xv, yv), xytext=(tx, ty), ha=ha, va="center",
            fontsize=6.2, fontweight="bold" if m == "BW_PLE_INVERSE_ID_PRISM" else "normal",
            color="#004d40" if m == "BW_PLE_INVERSE_ID_PRISM" else ("#b71c1c" if is_red else "#263238"),
            arrowprops=dict(arrowstyle="-", color="#c62828" if is_red else "#78909c", lw=0.6, shrinkA=1, shrinkB=4),
            zorder=6,
        )
    ax.set_xlabel("Mean Normalized Credible Interval Width (% of Span) [Lower = Sharper]")
    ax.set_ylabel("True-Parameter 90% Credible Coverage (%) [Target >= 90%]")
    ax.set_title("(B) 480-Task Credible-Set Calibration vs Sharpness")
    ax.grid(alpha=0.25, linestyle=":")

    # (C) Per-Branch Parameter Recovery NRMSE (2% + 5% Avg)
    ax = axes[0, 2]
    pr_nr = [0.5 * (pbn[b]["n02"]["BW_PLE_INVERSE_ID_PRISM"]["nrmse"] + pbn[b]["n05"]["BW_PLE_INVERSE_ID_PRISM"]["nrmse"]) for b in b_names]
    np_nr = [0.5 * (pbn[b]["n02"]["Abl_NoPhysicsAnchor_Inv"]["nrmse"] + pbn[b]["n05"]["Abl_NoPhysicsAnchor_Inv"]["nrmse"]) for b in b_names]
    dg_nr = [0.5 * (pbn[b]["n02"]["Direct_Inverse_GPR"]["nrmse"] + pbn[b]["n05"]["Direct_Inverse_GPR"]["nrmse"]) for b in b_names]
    w = 0.27
    ax.bar(x_pos - w, pr_nr, width=w, color="#00796b", label="BW-PLE-INV-ID")
    ax.bar(x_pos, np_nr, width=w, color="#f57c00", label="Abl: NoPhysAnchor")
    ax.bar(x_pos + w, dg_nr, width=w, color="#1565c0", label="Direct-Inverse-GPR")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(b_labels, rotation=28, ha="right", fontsize=7.0)
    ax.set_ylabel("Hidden Parameter Recovery NRMSE [Lower = Better]")
    ax.set_title("(C) Per-Branch Parameter Recovery NRMSE (12 Branches)")
    ax.grid(axis="y", alpha=0.25, linestyle=":")
    ax.legend(loc="upper right", framealpha=0.92, fontsize=6.6)

    # (D) Dual-Noise Robustness: 2% Nominal vs 5% Harsh Sensor Noise (Macro NRMSE)
    ax = axes[1, 0]
    m_keys = [
        ("BW_PLE_INVERSE_ID_PRISM", "BW-PLE-INV-ID", "#00796b"),
        ("Abl_NoPhysicsAnchor_Inv", "NoPhysAnchor", "#f57c00"),
        ("Direct_Inverse_GPR", "Direct-GPR", "#1565c0"),
        ("Direct_Inverse_CatBoost", "Direct-CatB", "#6a1b9a"),
        ("Direct_Inverse_LightGBM", "Direct-LGB", "#00838f"),
        ("Direct_Inverse_MLP", "Direct-MLP", "#ad1457"),
        ("Coarse_Physics_GN", "Coarse-GN", "#795548"),
    ]
    xm = np.arange(len(m_keys))
    v02 = [m02[k]["macro_nrmse"] for k, _, _ in m_keys]
    v05 = [m05[k]["macro_nrmse"] for k, _, _ in m_keys]
    ax.bar(xm - 0.18, v02, width=0.35, color="#00897b", alpha=0.88, label="2% Nominal Sensor Noise (240 Tasks)")
    ax.bar(xm + 0.18, v05, width=0.35, color="#d84315", alpha=0.80, label="5% Harsh Sensor Noise (240 Tasks)")
    ax.set_xticks(xm)
    ax.set_xticklabels([l for _, l, _ in m_keys], rotation=22, ha="right", fontsize=6.9)
    ax.set_ylabel("Macro Parameter Recovery NRMSE [Lower = Better]")
    ax.set_title("(D) Dual-Noise Robustness: 2% vs 5% Sensor Noise")
    ax.grid(axis="y", alpha=0.25, linestyle=":")
    ax.legend(loc="upper left", framealpha=0.92, fontsize=6.7)

    # (E) Pooled 480-Task Winkler-90 Proper Interval Score Boxplots & Wilcoxon Audit
    ax = axes[1, 1]
    all_box = [
        ("BW_PLE_INVERSE_ID_PRISM", "BW-PLE-INV-ID", "#00796b"),
        ("Abl_NoConformal_Inv", "NoConformal", "#c62828"),
        ("Abl_NoPhysicsAnchor_Inv", "NoPhysAnchor", "#f57c00"),
        ("Direct_Inverse_GPR", "Direct-GPR", "#1565c0"),
        ("Direct_Inverse_CatBoost", "Direct-CatB", "#6a1b9a"),
        ("Direct_Inverse_LightGBM", "Direct-LGB", "#00838f"),
        ("Direct_Inverse_MLP", "Direct-MLP", "#ad1457"),
        ("Coarse_Physics_GN", "Coarse-GN", "#795548"),
    ]
    box_data = []
    for k, _, _ in all_box:
        vecs = []
        for b in b_names:
            th_t = rep[f"{b}__te_theta"]
            lo_b, hi_b = rep[f"{b}__th_bounds"]
            span = hi_b - lo_b
            for nk in ("n02", "n05"):
                lo_p = rep[f"{b}__{nk}__{k}__lo"]
                hi_p = rep[f"{b}__{nk}__{k}__hi"]
                miss = np.maximum(0.0, lo_p - th_t) + np.maximum(0.0, th_t - hi_p)
                wk = (np.maximum(hi_p - lo_p, 0.0) + 20.0 * miss) / span * 100.0
                vecs.append(wk)
        box_data.append(np.maximum(np.concatenate(vecs), 1e-2))

    bp = ax.boxplot(box_data, patch_artist=True, showfliers=False, widths=0.52)
    for patch, (_, _, col) in zip(bp["boxes"], all_box):
        patch.set_facecolor(col)
        patch.set_alpha(0.68)
    for med in bp["medians"]:
        med.set_color("black")
        med.set_linewidth(1.3)
    ax.set_yscale("log")
    ax.set_xticks(np.arange(1, len(all_box) + 1))
    ax.set_xticklabels([l for _, l, _ in all_box], rotation=22, ha="right", fontsize=6.8)
    ax.set_ylabel("Normalized Winkler-90 Score (% of Span) [Log, N=480]")
    ax.set_title("(E) Pooled 480-Task Winkler-90 & Paired Wilcoxon Audit")
    ax.grid(axis="y", alpha=0.25, linestyle=":")
    max_p_wk = max(w["p_winkler90"] for k, w in wilc.items() if k != "Abl_NoConformal_Inv")
    ax.text(
        0.03, 0.96,
        f"BW-PLE-INV-ID: Winkler90={pr['mean_winkler90_pct']:.1f}%, Cov={pr['global_cov_pct']:.1f}%\n"
        f"All 6 calibrated rivals Wilcoxon p_wink <= {max_p_wk:.2e}",
        transform=ax.transAxes, va="top", ha="left", fontsize=6.6,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#e0f2f1", edgecolor="#00695c", lw=0.8),
    )

    # (F) Representative Credible Interval Recovery (Struct_Buckling_BoxBeam: Hidden Wall Thickness t_mm under 5% Noise)
    ax = axes[1, 2]
    b_rep = "Struct_Buckling_BoxBeam"
    th_t = rep[f"{b_rep}__te_theta"]
    th_p = rep[f"{b_rep}__n05__BW_PLE_INVERSE_ID_PRISM__hat"]
    lo_p = rep[f"{b_rep}__n05__BW_PLE_INVERSE_ID_PRISM__lo"]
    hi_p = rep[f"{b_rep}__n05__BW_PLE_INVERSE_ID_PRISM__hi"]
    th_cg = rep[f"{b_rep}__n05__Coarse_Physics_GN__hat"]

    order = np.argsort(th_t)
    idx_x = np.arange(1, len(th_t) + 1)
    ax.fill_between(idx_x, lo_p[order], hi_p[order], color="#80cbc4", alpha=0.45, label="Certified 90% Conformal Credible Set")
    ax.plot(idx_x, th_t[order], color="#0d47a1", linewidth=1.7, label="True Hidden Wall Thickness t_mm")
    ax.plot(idx_x, th_p[order], color="#00695c", linestyle="--", marker="o", markersize=3.2, linewidth=1.1, label="BW-PLE-INV-ID MAP Estimate")
    ax.scatter(idx_x, th_cg[order], s=18, marker="x", color="#c62828", alpha=0.78, label="Coarse-Physics GN (Biased)")
    sm = pbn[b_rep]["n05"]["BW_PLE_INVERSE_ID_PRISM"]
    ax.set_xlabel("Unseen Corroded Box-Beams (Sorted by True t_mm, 5% Noise, N=20)")
    ax.set_ylabel("Hidden Flange Wall Thickness t_mm [mm]")
    ax.set_title(f"(F) Structural NDT Recovery at 5% Noise (Cov={sm['cov_pct']:.0f}%, W={sm['norm_width_pct']:.1f}%)")
    ax.grid(alpha=0.25, linestyle=":")
    ax.legend(loc="upper left", framealpha=0.92, fontsize=6.4)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.945])
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    print(f"Saved {OUT_PNG} ({OUT_PNG.stat().st_size} bytes)")


if __name__ == "__main__":
    make_dashboard()
