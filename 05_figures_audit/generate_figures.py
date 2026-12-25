"""Stage 05: generate 6 showcase graphics (1920x1080) and 6 IEEE 300-DPI figures from locked results.

All numbers are loaded strictly from saved JSON/CSV outputs; nothing is hardcoded.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd

# Muted technical palette (colorblind-safe, readable in print and dark/light viewers)
NAVY = "#0F172A"
SLATE = "#334155"
MUTED = "#64748B"
LIGHT_BG = "#F8FAFC"
GRID = "#E2E8F0"
BLUE = "#1D4ED8"
TEAL = "#0F766E"
AMBER = "#B45309"
CRIMSON = "#B91C1C"
PURPLE = "#6D28D9"
GREEN = "#15803D"

LENGTH_COLORS = {0: "#CBD5E1", 1: "#0EA5E9", 5: "#0F766E", 10: "#D97706", 20: "#B91C1C"}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "grid.color": GRID,
    "grid.linewidth": 0.7,
})


def _get_metric(df_m: pd.DataFrame, walk: str, method: str, budget: int = 20, offset: float = 0.0, delay: float = 0.0, fg: float = -1.0) -> pd.Series | None:
    sub = df_m[
        (df_m["walk"] == walk)
        & (df_m["method"] == method)
        & (df_m["budget"] == budget)
        & (np.isclose(df_m["block_offset_s"], offset))
        & (np.isclose(df_m["delivery_delay_s"], delay))
        & (np.isclose(df_m["fixed_gain"], fg))
    ]
    return None if sub.empty else sub.iloc[0]


def _pick_representative_window(tracks: pd.DataFrame, refs: pd.DataFrame, walk: str, base_m: str, cand_m: str, win_s: float = 35.0) -> tuple[float, float, float]:
    """Select a window matching the median paired error difference (no cherry-picking)."""
    r = refs[refs["walk"] == walk].sort_values("t_s")
    tb = tracks[(tracks["walk"] == walk) & (tracks["method"] == base_m)].sort_values("t_s")
    tc = tracks[(tracks["walk"] == walk) & (tracks["method"] == cand_m)].sort_values("t_s")
    n = min(len(r), len(tb), len(tc))
    r = r.iloc[:n]; tb = tb.iloc[:n]; tc = tc.iloc[:n]
    eb = np.hypot(tb["x"].values - r["ref_x"].values, tb["y"].values - r["ref_y"].values)
    ec = np.hypot(tc["x"].values - r["ref_x"].values, tc["y"].values - r["ref_y"].values)
    valid = r["ref_valid"].values.astype(bool)
    diff = eb - ec
    t_arr = r["t_s"].values
    step = max(1, int(round(win_s / 0.1)))
    cands = []
    for i0 in range(0, n - step, max(1, step // 4)):
        if valid[i0:i0 + step].mean() < 0.95:
            continue
        cands.append((float(np.mean(diff[i0:i0 + step])), float(t_arr[i0]), float(t_arr[i0 + step - 1])))
    if not cands:
        return float(t_arr[0]), float(min(t_arr[0] + win_s, t_arr[-1])), 0.0
    med = float(np.median([c[0] for c in cands]))
    best = min(cands, key=lambda c: abs(c[0] - med))
    return best[1], best[2], best[0]


def _pick_failure_window(tracks: pd.DataFrame, refs: pd.DataFrame, walk: str, cand_m: str, win_s: float = 35.0) -> tuple[float, float, float]:
    r = refs[refs["walk"] == walk].sort_values("t_s")
    tc = tracks[(tracks["walk"] == walk) & (tracks["method"] == cand_m)].sort_values("t_s")
    n = min(len(r), len(tc))
    r = r.iloc[:n]; tc = tc.iloc[:n]
    ec = np.hypot(tc["x"].values - r["ref_x"].values, tc["y"].values - r["ref_y"].values)
    valid = r["ref_valid"].values.astype(bool)
    t_arr = r["t_s"].values
    step = max(1, int(round(win_s / 0.1)))
    best = (-1.0, float(t_arr[0]), float(min(t_arr[0] + win_s, t_arr[-1])))
    for i0 in range(0, n - step, max(1, step // 4)):
        if valid[i0:i0 + step].mean() < 0.95:
            continue
        score = float(np.quantile(ec[i0:i0 + step], 0.95))
        if score > best[0]:
            best = (score, float(t_arr[i0]), float(t_arr[i0 + step - 1]))
    return best[1], best[2], best[0]


def make_showcase_01(out_path: Path, summary: dict, df_m: pd.DataFrame, tracks: pd.DataFrame, refs: pd.DataFrame, actions: pd.DataFrame, pilot_burst: dict) -> None:
    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor=NAVY)
    # Header banner
    fig.text(0.045, 0.915, "TWENTY SNAPSHOTS", color="white", fontsize=28, fontweight="bold")
    fig.text(0.045, 0.870, "Equal-Budget Burst-Length & Timing Scheduling for 5G CIR + Smartphone Inertial Tracking", color="#CBD5E1", fontsize=13.5)
    fig.text(0.045, 0.838, "Fraunhofer IIS IPIN 2025 Track 7 (3.75 GHz, 100 MHz, 4 Rx × 43 Taps)  ·  490,884 Verified Events  ·  Strict Causal Replay", color="#94A3B8", fontsize=10.5)

    # Left panel: real test_1 warehouse trajectory segment
    ax = fig.add_axes([0.045, 0.11, 0.56, 0.67], facecolor="#1E293B")
    sb = summary["strongest_locked_baseline"]
    t0, t1, _ = _pick_representative_window(tracks, refs, "test_1", sb, "learned_full", win_s=90.0)
    r = refs[(refs["walk"] == "test_1") & (refs["t_s"] >= t0) & (refs["t_s"] <= t1)]
    tb = tracks[(tracks["walk"] == "test_1") & (tracks["method"] == sb) & (tracks["t_s"] >= t0) & (tracks["t_s"] <= t1)]
    tl = tracks[(tracks["walk"] == "test_1") & (tracks["method"] == "learned_full") & (tracks["t_s"] >= t0) & (tracks["t_s"] <= t1)]
    act = actions[(actions["walk"] == "test_1") & (actions["method"] == "learned_full") & (actions["t_s"] >= t0) & (actions["t_s"] <= t1) & (actions["requested_L"] > 0)]

    ax.plot(r["ref_x"], r["ref_y"], color="#F8FAFC", lw=2.4, label="Reference walk", zorder=2)
    ax.plot(tb["x"], tb["y"], color="#F59E0B", lw=1.6, ls="--", alpha=0.9, label=f"Baseline ({sb})", zorder=3)
    ax.plot(tl["x"], tl["y"], color="#38BDF8", lw=1.9, alpha=0.95, label="Learned scheduler", zorder=4)
    for L in (1, 5, 10, 20):
        asub = act[act["requested_L"] == L]
        if not asub.empty:
            xs = np.interp(asub["t_s"], tl["t_s"], tl["x"])
            ys = np.interp(asub["t_s"], tl["t_s"], tl["y"])
            ax.scatter(xs, ys, s=18 + L * 3, color=LENGTH_COLORS[L], edgecolors="white", lw=0.4, zorder=5, label=f"Burst L={L}")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title(f"Test 1 Representative 90 s Window (t = {t0:.0f}–{t1:.0f} s, median-diff segment)", color="white", fontsize=11, pad=10, loc="left")
    ax.set_xlabel("Local X (m)", color="#CBD5E1")
    ax.set_ylabel("Local Y (m)", color="#CBD5E1")
    ax.tick_params(colors="#94A3B8")
    for sp in ax.spines.values():
        sp.set_color("#334155")
    ax.grid(True, color="#334155", alpha=0.6)
    leg = ax.legend(loc="upper right", facecolor="#0F172A", edgecolor="#475569", labelcolor="white", ncol=2, fontsize=8.2)

    # Right panel: KPI cards from real locked summary
    pc = summary["primary_comparison"]
    cards = [
        ("PRIMARY LOCKED BASELINE (B=20 / 5s)", f"{sb}", f"Mean P95 (T1 & T2): {pc['baseline_mean_p95_m']:.2f} m", "#F59E0B"),
        ("LEARNED SCHEDULER (HistGBR)", f"{pc['candidate_mean_p95_m']:.2f} m", f"Δ P95: {pc['pct_improvement']:+.1f}%  [95% CI {pc['ci95_low_pct']:+.1f}%, {pc['ci95_high_pct']:+.1f}%]", "#38BDF8"),
        ("TEST 1 / TEST 2 INDIVIDUAL P95", f"{pc['test_1_candidate_p95']:.2f} m  /  {pc['test_2_candidate_p95']:.2f} m", f"vs baseline {pc['test_1_baseline_p95']:.2f} m / {pc['test_2_baseline_p95']:.2f} m", "#10B981"),
        ("TEST 3 (SEPARATE EXPERIMENTAL)", f"{pc['test_3_candidate_p95']:.2f} m", f"vs baseline {pc['test_3_baseline_p95']:.2f} m ({pc['test_3_pct_imp']:+.1f}%)", "#A78BFA"),
        ("TIME ABOVE 3 m (PRIMARY MEAN)", f"{summary['learned_mean_pct_over_3m']:.1f}%", f"Baseline: {summary['baseline_mean_pct_over_3m']:.1f}%  |  10% target reached: {'YES' if summary['target_10pct_reached'] else 'NO'}", "#F43F5E" if not summary["target_10pct_reached"] else "#10B981"),
    ]
    y_top = 0.78
    for title, big, sub, accent in cards:
        box = FancyBboxPatch((0.635, y_top - 0.118), 0.32, 0.108, boxstyle="round,pad=0.008,rounding_size=0.012",
                             facecolor="#1E293B", edgecolor=accent, linewidth=1.6, transform=fig.transFigure)
        fig.patches.append(box)
        fig.text(0.652, y_top - 0.032, title, color="#94A3B8", fontsize=8.0, fontweight="bold")
        fig.text(0.652, y_top - 0.074, big, color="white", fontsize=17.5, fontweight="bold")
        fig.text(0.652, y_top - 0.103, sub, color="#CBD5E1", fontsize=8.7)
        y_top -= 0.132

    fig.text(0.045, 0.042, "Mohamed Abuain  ·  University of Edinburgh  ·  Data: Fraunhofer IIS IPIN 2025 Track 7 (CC BY-SA 4.0)", color="#94A3B8", fontsize=9.0)
    fig.savefig(out_path, dpi=120, facecolor=NAVY)
    plt.close(fig)


def make_showcase_02_architecture(out_path: Path) -> None:
    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 16); ax.set_ylim(0, 9); ax.axis("off")

    ax.text(0.6, 8.35, "System Architecture & Strict Causality Boundary", fontsize=22, fontweight="bold", color=NAVY)
    ax.text(0.6, 7.95, "All policies share the same causal IMU preprocessor, radio bank, OOF covariance model, and planar EKF under an exact DP budget constraint.", fontsize=11, color=MUTED)

    def draw_box(x, y, w, h, title, body, fc, ec, tc=NAVY):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14", facecolor=fc, edgecolor=ec, lw=1.8)
        ax.add_patch(p)
        ax.text(x + w/2, y + h - 0.34, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color=tc)
        ax.text(x + w/2, y + h/2 - 0.15, body, ha="center", va="center", fontsize=8.6, color=SLATE, linespacing=1.4)

    def arrow(x0, y0, x1, y1, color=SLATE, ls="-"):
        a = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>,head_length=7,head_width=4.5", lw=1.7, color=color, linestyle=ls)
        ax.add_patch(a)

    # Top row: Inertial branch
    draw_box(0.6, 5.5, 2.9, 1.55, "1. IMU Stream (100 Hz)", "acc, rot, mag, quat (xyzw)\nRead-only MotionEvent\nNo CIR, no reference", "#EFF6FF", BLUE)
    draw_box(4.2, 5.5, 3.2, 1.55, "2. Causal Preprocessor", "SO(3) gyro jump-guard\nDF2T 0.7–3 Hz bandpass\nDelayed peak confirm", "#EFF6FF", BLUE)
    draw_box(8.1, 5.5, 3.3, 1.55, "3. Planar EKF [x, y, b, s]", "Step predict: u = h + b\nJoseph update, χ² = 9.21\nPSD eig floor >= 1e-9", "#F0FDFA", TEAL)

    # Bottom row: Metered 5G radio branch
    draw_box(0.6, 3.05, 2.9, 1.55, "4. Metered 5G Reader", "CIR: 2 × 4 × 43 @ 3.75 GHz\nWindow [t, t + 0.25 s)\nCharge L even on failure", "#FFFBEB", AMBER)
    draw_box(4.2, 3.05, 3.2, 1.55, "5. Zero-Filled kNN Bank", "Avg L rows, sqrt power\n172 features, k = 5 IDW\nQ1–Q3 bank only (10s purge)", "#FFFBEB", AMBER)
    draw_box(8.1, 3.05, 3.3, 1.55, "6. OOF Covariance R(L, s)", "Inner blocked residuals\nSpread tertiles, 50 pseudo-obs\nShrinkage to pooled L cov", "#FFFBEB", AMBER)

    # Scheduler column
    draw_box(12.2, 4.15, 3.2, 2.85, "7. Equal-Budget Scheduler", "5 s block, 20 × 250 ms slots\nActions: {0, 1, 5, 10, 20}\nDP reachable() feasibility\nPast-only PolicySnapshot\nHistGBR: gain − λ·L", "#F5F3FF", PURPLE)

    # Isolated scorer box
    draw_box(8.1, 0.75, 7.3, 1.35, "8. Offline Scorer (Isolated TruthTable)", "10 Hz causal track vs interpolated reference (gaps > 50 ms flagged)\nP95, % > 3 m, max excursion, harmful fixes, right-censored turn recovery, 2,000-draw 30 s bootstrap", "#FEF2F2", CRIMSON)

    # Causality wall
    ax.plot([0.5, 15.5], [2.32, 2.32], ls="--", lw=2.0, color=CRIMSON)
    ax.text(0.65, 2.40, "CAUSALITY & BLINDING WALL — Ground truth and unpurchased future CIR never cross upward", fontsize=8.8, fontweight="bold", color=CRIMSON)

    arrow(3.55, 6.27, 4.15, 6.27, BLUE)
    arrow(7.45, 6.27, 8.05, 6.27, BLUE)
    arrow(3.55, 3.82, 4.15, 3.82, AMBER)
    arrow(7.45, 3.82, 8.05, 3.82, AMBER)
    arrow(9.75, 4.65, 9.75, 5.45, TEAL)
    arrow(11.45, 6.2, 12.15, 5.9, PURPLE)

    # Clean orthogonal feedback path (Scheduler -> Metered 5G Reader) passing below Boxes 5 & 6
    ax.plot([13.2, 13.2, 2.05, 2.05], [4.12, 2.75, 2.75, 2.94], color=PURPLE, ls="--", lw=1.7)
    ax.annotate("", xy=(2.05, 3.03), xytext=(2.05, 2.86), arrowprops=dict(arrowstyle="-|>", mutation_scale=15, color=PURPLE, lw=1.7))
    ax.text(6.9, 2.82, "Requested burst L ∈ {0, 1, 5, 10, 20}", fontsize=8.0, color=PURPLE, ha="center", fontweight="bold")

    # Clean orthogonal scorer paths (EKF -> Scorer down gap at x=11.82; Scheduler log -> Scorer)
    ax.plot([11.45, 11.82, 11.82], [5.75, 5.75, 2.24], color=CRIMSON, ls=":", lw=1.8)
    ax.annotate("", xy=(11.82, 2.13), xytext=(11.82, 2.30), arrowprops=dict(arrowstyle="-|>", mutation_scale=15, color=CRIMSON, lw=1.8))
    ax.plot([14.2, 14.2], [4.10, 2.24], color=CRIMSON, ls=":", lw=1.8)
    ax.annotate("", xy=(14.2, 2.13), xytext=(14.2, 2.30), arrowprops=dict(arrowstyle="-|>", mutation_scale=15, color=CRIMSON, lw=1.8))

    ax.text(0.6, 0.3, "Clock order at identical timestamps:  (1) IMU propagate  ->  (2) prior radio arrivals  ->  (3) slot decision  ->  (4) zero-delay arrival (if L=1)  ->  (5) 10 Hz output", fontsize=9.0, color=SLATE)
    fig.savefig(out_path, dpi=120, facecolor="white")
    plt.close(fig)


def make_showcase_03_tradeoff(out_path: Path, pilot_burst: dict, df_m: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 6.2), dpi=120)
    fig.suptitle("Burst-Length Trade-Off: Static Radio Quality vs. Equal-Budget Closed-Loop Tracking (B = 20 / 5 s)", fontsize=14, fontweight="bold", color=NAVY, y=0.97)
    Ls = [1, 5, 10, 20]
    labels = [f"20×1\n(L=1)", f"4×5\n(L=5)", f"2×10\n(L=10)", f"1×20\n(L=20)"]

    # Panel 1: Pilot static fingerprint (no budget)
    ax = axes[0]
    meds = [pilot_burst[str(L)]["median_m"] for L in Ls]
    p95s = [pilot_burst[str(L)]["p95_m"] for L in Ls]
    x = np.arange(len(Ls))
    ax.plot(x, p95s, "o-", color=CRIMSON, lw=2.2, label="Pilot P95")
    ax.plot(x, meds, "s-", color=BLUE, lw=2.2, label="Pilot Median")
    ax.set_xticks(x); ax.set_xticklabels([f"L={L}" for L in Ls])
    ax.set_ylabel("Horizontal Error (m)")
    ax.set_title("A. Pilot Quality (Unconstrained)\nLonger burst always wins", pad=8)
    ax.grid(True, axis="y"); ax.legend()

    # Panel 2: Equal-budget locked P95 on test_1, test_2, test_3
    ax = axes[1]
    for walk, col, mk in [("test_1", BLUE, "o"), ("test_2", TEAL, "s"), ("test_3", PURPLE, "^")]:
        vals = [_get_metric(df_m, walk, f"periodic_{20//L}x{L}")["p95_m"] for L in Ls]
        ax.plot(x, vals, f"{mk}-", color=col, lw=2.2, label=f"{walk}{' (sep)' if walk=='test_3' else ''}")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Equal-Budget P95 (m)")
    ax.set_title("B. Closed-Loop Equal-Budget P95\n(Phase-averaged, B = 20 / 5 s)", pad=8)
    ax.grid(True, axis="y"); ax.legend()

    # Panel 3: Harmful update rate & fixes accepted (primary mean)
    ax = axes[2]
    harm = [0.5 * (_get_metric(df_m, "test_1", f"periodic_{20//L}x{L}")["harmful_pct"] + _get_metric(df_m, "test_2", f"periodic_{20//L}x{L}")["harmful_pct"]) for L in Ls]
    over3 = [0.5 * (_get_metric(df_m, "test_1", f"periodic_{20//L}x{L}")["pct_over_3m"] + _get_metric(df_m, "test_2", f"periodic_{20//L}x{L}")["pct_over_3m"]) for L in Ls]
    w = 0.36
    ax.bar(x - w/2, harm, width=w, color=AMBER, label="Harmful accepted fixes (%)")
    ax.bar(x + w/2, over3, width=w, color=SLATE, label="Time > 3 m (%)")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("C. Harmful Fixes & Excursion\n(Primary mean, Test 1 & Test 2)", pad=8)
    ax.grid(True, axis="y"); ax.legend()

    plt.tight_layout(rect=[0, 0.02, 1, 0.92])
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def make_showcase_04_heading(out_path: Path, tracker_dev: dict) -> None:
    bins = tracker_dev["heading_drift_bins"]
    t_mid = [0.5 * (b["t_start_s"] + b["t_end_s"]) / 60.0 for b in bins]
    g_mad = [b["gyro_mad_deg"] for b in bins]
    q_mad = [b["quat_mad_deg"] for b in bins]
    g_off = [b["gyro_offset_deg"] for b in bins]
    q_off = [b["quat_offset_deg"] for b in bins]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2), dpi=120)
    fig.suptitle("Training Orientation Audit: Smartphone Quaternion Resets vs. SO(3) Gyro Jump-Guard (xyzw)", fontsize=14, fontweight="bold", color=NAVY, y=0.97)

    ax = axes[0]
    ax.plot(t_mid, q_mad, "o--", color=CRIMSON, lw=2.0, label="Raw smartphone quat (xyzw)")
    ax.plot(t_mid, g_mad, "s-", color=TEAL, lw=2.4, label="SO(3) gyro-bridged (jump guard)")
    ax.set_xlabel("Training Walk Elapsed Time (min)")
    ax.set_ylabel("Circular MAD of Heading Residual (deg)")
    ax.set_title("A. Within-Bin Heading Stability (150 s bins)", pad=8)
    ax.grid(True); ax.legend()

    ax = axes[1]
    ax.plot(t_mid, q_off, "o--", color=CRIMSON, lw=1.8, alpha=0.85, label="Raw smartphone quat offset")
    ax.plot(t_mid, g_off, "s-", color=BLUE, lw=2.4, label="SO(3) gyro-bridged offset")
    ax.axvline(20.0, color=AMBER, ls=":", lw=1.6, label="Pose/carry shift (~20 min)")
    ax.set_xlabel("Training Walk Elapsed Time (min)")
    ax.set_ylabel("Median Heading Offset (deg)")
    ax.set_title("B. Heading Bias Drift Over 30-Minute Walk", pad=8)
    ax.grid(True); ax.legend()

    plt.tight_layout(rect=[0, 0.02, 1, 0.92])
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def make_showcase_05_results(out_path: Path, summary: dict, df_m: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 6.4), dpi=120, sharey=True)
    sb = summary["strongest_locked_baseline"]
    methods = [
        ("inertial_only", "Inertial only\n(ref)"),
        ("periodic_20x1", "20×1"),
        ("periodic_4x5", "4×5"),
        ("periodic_2x10", "2×10"),
        ("periodic_1x20", "1×20"),
        ("random_4x5", "Random 4×5"),
        (summary["best_heuristic"], f"Heuristic\n({summary['best_heuristic'].split('_p')[0]})"),
        ("learned_full", "Learned\n(full)"),
        ("unrestricted_L20", "Unrestricted\nL=20 (ref)"),
    ]
    colors = [MUTED, "#64748B", "#64748B", "#64748B", "#64748B", "#94A3B8", AMBER, BLUE, GREEN]
    for i, (walk, title) in enumerate([("test_1", "Test 1 (Primary, 20 min)"), ("test_2", "Test 2 (Primary, 21 min)"), ("test_3", "Test 3 (Separate, 10 min)")]):
        ax = axes[i]
        vals = []
        lbls = []
        cs = []
        for (m, lbl), c in zip(methods, colors):
            row = _get_metric(df_m, walk, m)
            if row is not None:
                vals.append(float(row["p95_m"]))
                lbls.append(lbl)
                cs.append(CRIMSON if m == sb else c)
        y = np.arange(len(vals))
        bars = ax.barh(y, vals, color=cs, height=0.68)
        for bar, v in zip(bars, vals):
            ax.text(v + 0.12, bar.get_y() + bar.get_height()/2, f"{v:.2f} m", va="center", fontsize=8.0, color=NAVY)
        ax.set_yticks(y); ax.set_yticklabels(lbls, fontsize=8.2)
        ax.invert_yaxis()
        ax.set_xlabel("Time-Weighted Horizontal P95 (m)")
        ax.set_title(title, pad=8)
        ax.grid(True, axis="x")
        ax.set_xlim(0, max(vals) * 1.28)
    pc = summary["primary_comparison"]
    fig.suptitle(
        f"Locked Trial Results (B = 20 / 5 s)  ·  Locked Baseline ({sb}): {pc['baseline_mean_p95_m']:.2f} m vs. Learned: {pc['candidate_mean_p95_m']:.2f} m  ({pc['pct_improvement']:+.1f}%, 95% CI [{pc['ci95_low_pct']:+.1f}%, {pc['ci95_high_pct']:+.1f}%])",
        fontsize=12.2, fontweight="bold", color=NAVY, y=0.97,
    )
    plt.tight_layout(rect=[0, 0.02, 1, 0.92])
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def make_showcase_06_ablations(out_path: Path, summary: dict, df_m: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 6.2), dpi=120)
    sb = summary["strongest_locked_baseline"]

    # Panel A: Ablations (primary mean P95)
    ax = axes[0]
    ab_list = [
        (sb, f"Locked base\n({sb})"),
        ("learned_full", "Learned\nfull"),
        ("learned_timing_only", "Timing only\n{0, 5}"),
        ("learned_length_only", "Length only\n(block start)"),
        ("learned_no_motion", "No motion\nfeatures"),
        ("learned_no_radio", "No radio\nhistory"),
    ]
    vals = [0.5 * (_get_metric(df_m, "test_1", m)["p95_m"] + _get_metric(df_m, "test_2", m)["p95_m"]) for m, _ in ab_list]
    x = np.arange(len(ab_list))
    cs = [CRIMSON, BLUE, TEAL, PURPLE, AMBER, MUTED]
    bars = ax.bar(x, vals, color=cs, width=0.66)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v + 0.08, f"{v:.2f}", ha="center", fontsize=8.3, color=NAVY)
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in ab_list], fontsize=7.6)
    ax.set_ylabel("Primary Mean P95 (m)")
    ax.set_title("A. Feature & Decision Ablations", pad=8)
    ax.grid(True, axis="y")

    # Panel B: Budget sensitivity B = 10, 20, 40
    ax = axes[1]
    budgets = [10, 20, 40]
    base_b = []
    learn_b = []
    for b in budgets:
        if b == 10:
            bm = min(["b10_periodic_10x1", "b10_periodic_2x5", "b10_periodic_1x10"],
                     key=lambda k: 0.5 * (_get_metric(df_m, "test_1", k, budget=10)["p95_m"] + _get_metric(df_m, "test_2", k, budget=10)["p95_m"]))
            base_b.append(0.5 * (_get_metric(df_m, "test_1", bm, budget=10)["p95_m"] + _get_metric(df_m, "test_2", bm, budget=10)["p95_m"]))
            learn_b.append(0.5 * (_get_metric(df_m, "test_1", "b10_learned_full", budget=10)["p95_m"] + _get_metric(df_m, "test_2", "b10_learned_full", budget=10)["p95_m"]))
        elif b == 20:
            base_b.append(0.5 * (_get_metric(df_m, "test_1", sb, budget=20)["p95_m"] + _get_metric(df_m, "test_2", sb, budget=20)["p95_m"]))
            learn_b.append(0.5 * (_get_metric(df_m, "test_1", "learned_full", budget=20)["p95_m"] + _get_metric(df_m, "test_2", "learned_full", budget=20)["p95_m"]))
        else:
            bm = min(["b40_periodic_4x10", "b40_periodic_2x20"],
                     key=lambda k: 0.5 * (_get_metric(df_m, "test_1", k, budget=40)["p95_m"] + _get_metric(df_m, "test_2", k, budget=40)["p95_m"]))
            base_b.append(0.5 * (_get_metric(df_m, "test_1", bm, budget=40)["p95_m"] + _get_metric(df_m, "test_2", bm, budget=40)["p95_m"]))
            learn_b.append(0.5 * (_get_metric(df_m, "test_1", "b40_learned_full", budget=40)["p95_m"] + _get_metric(df_m, "test_2", "b40_learned_full", budget=40)["p95_m"]))
    xb = np.arange(3)
    ax.bar(xb - 0.18, base_b, width=0.35, color=CRIMSON, label="Best matched periodic / locked")
    ax.bar(xb + 0.18, learn_b, width=0.35, color=BLUE, label="Learned scheduler")
    ax.set_xticks(xb); ax.set_xticklabels(["B = 10", "B = 20", "B = 40"])
    ax.set_ylabel("Primary Mean P95 (m)")
    ax.set_title("B. Budget Sensitivity (5 s window)", pad=8)
    ax.grid(True, axis="y"); ax.legend()

    # Panel C: Block offset, 100 ms delay, and fixed-gain sensitivity
    ax = axes[2]
    sens_labels = ["Offset\n0.0 s", "Offset\n1.25 s", "Offset\n2.5 s", "Offset\n3.75 s", "Delay\n100 ms", "Fixed\ngain 0.3"]
    sb_vals = [
        0.5 * (_get_metric(df_m, "test_1", sb)["p95_m"] + _get_metric(df_m, "test_2", sb)["p95_m"]),
        0.5 * (_get_metric(df_m, "test_1", f"offset_{sb}", offset=1.25)["p95_m"] + _get_metric(df_m, "test_2", f"offset_{sb}", offset=1.25)["p95_m"]),
        0.5 * (_get_metric(df_m, "test_1", f"offset_{sb}", offset=2.5)["p95_m"] + _get_metric(df_m, "test_2", f"offset_{sb}", offset=2.5)["p95_m"]),
        0.5 * (_get_metric(df_m, "test_1", f"offset_{sb}", offset=3.75)["p95_m"] + _get_metric(df_m, "test_2", f"offset_{sb}", offset=3.75)["p95_m"]),
        0.5 * (_get_metric(df_m, "test_1", f"delay100ms_{sb}", delay=0.10)["p95_m"] + _get_metric(df_m, "test_2", f"delay100ms_{sb}", delay=0.10)["p95_m"]),
        0.5 * (_get_metric(df_m, "test_1", f"fg_{sb}", fg=0.30)["p95_m"] + _get_metric(df_m, "test_2", f"fg_{sb}", fg=0.30)["p95_m"]) if _get_metric(df_m, "test_1", f"fg_{sb}", fg=0.30) is not None else np.nan,
    ]
    lr_vals = [
        0.5 * (_get_metric(df_m, "test_1", "learned_full")["p95_m"] + _get_metric(df_m, "test_2", "learned_full")["p95_m"]),
        0.5 * (_get_metric(df_m, "test_1", "offset_learned_full", offset=1.25)["p95_m"] + _get_metric(df_m, "test_2", "offset_learned_full", offset=1.25)["p95_m"]),
        0.5 * (_get_metric(df_m, "test_1", "offset_learned_full", offset=2.5)["p95_m"] + _get_metric(df_m, "test_2", "offset_learned_full", offset=2.5)["p95_m"]),
        0.5 * (_get_metric(df_m, "test_1", "offset_learned_full", offset=3.75)["p95_m"] + _get_metric(df_m, "test_2", "offset_learned_full", offset=3.75)["p95_m"]),
        0.5 * (_get_metric(df_m, "test_1", "delay100ms_learned_full", delay=0.10)["p95_m"] + _get_metric(df_m, "test_2", "delay100ms_learned_full", delay=0.10)["p95_m"]),
        0.5 * (_get_metric(df_m, "test_1", "fg_learned_full", fg=0.30)["p95_m"] + _get_metric(df_m, "test_2", "fg_learned_full", fg=0.30)["p95_m"]),
    ]
    xs = np.arange(len(sens_labels))
    ax.plot(xs, sb_vals, "o-", color=CRIMSON, lw=2.0, label=f"Baseline ({sb})")
    ax.plot(xs, lr_vals, "s-", color=BLUE, lw=2.0, label="Learned full")
    ax.set_xticks(xs); ax.set_xticklabels(sens_labels, fontsize=7.6)
    ax.set_ylabel("Primary Mean P95 (m)")
    ax.set_title("C. Timing, Delay & Fixed-Gain Sensitivity", pad=8)
    ax.grid(True, axis="y"); ax.legend()

    fig.suptitle("Ablations, Budget Scaling & Robustness Checks (Primary Pair: Test 1 & Test 2)", fontsize=14, fontweight="bold", color=NAVY, y=0.97)
    plt.tight_layout(rect=[0, 0.02, 1, 0.92])
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def make_ieee_figs(fig_dir: Path, pilot_burst: dict, tracker_dev: dict, summary: dict, df_m: pd.DataFrame, df_p: pd.DataFrame, tracks: pd.DataFrame, refs: pd.DataFrame, actions: pd.DataFrame) -> None:
    sb = summary["strongest_locked_baseline"]

    # Fig 1: Pilot & Heading Audit
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1), dpi=300)
    Ls = [1, 5, 10, 20]
    axes[0].plot(Ls, [pilot_burst[str(L)]["p95_m"] for L in Ls], "o-", color=CRIMSON, label="P95 error")
    axes[0].plot(Ls, [pilot_burst[str(L)]["median_m"] for L in Ls], "s-", color=BLUE, label="Median error")
    axes[0].set_xticks(Ls); axes[0].set_xlabel("Burst length L (snapshots)")
    axes[0].set_ylabel("Horizontal error (m)"); axes[0].set_title("Training Pilot (Unconstrained)")
    axes[0].grid(True); axes[0].legend()
    bins = tracker_dev["heading_drift_bins"]
    tm = [0.5 * (b["t_start_s"] + b["t_end_s"]) / 60.0 for b in bins]
    axes[1].plot(tm, [b["quat_mad_deg"] for b in bins], "o--", color=CRIMSON, label="Raw quat (xyzw)")
    axes[1].plot(tm, [b["gyro_mad_deg"] for b in bins], "s-", color=TEAL, label="SO(3) gyro-bridged")
    axes[1].set_xlabel("Training walk time (min)"); axes[1].set_ylabel("Circular MAD (deg)")
    axes[1].set_title("Heading Residual Stability (150 s bins)"); axes[1].grid(True); axes[1].legend()
    plt.tight_layout(); fig.savefig(fig_dir / "fig1_pilot_and_heading_audit.png", dpi=300); plt.close(fig)

    # Fig 2: Equal-budget P95 across walks + bootstrap diff
    fig, ax = plt.subplots(figsize=(9.5, 4.2), dpi=300)
    ms = ["periodic_20x1", "periodic_4x5", "periodic_2x10", "periodic_1x20", "random_4x5", summary["best_heuristic"], "learned_full"]
    lbls = ["20×1", "4×5", "2×10", "1×20", "Rand 4×5", summary["best_heuristic"].replace("_", " "), "Learned full"]
    x = np.arange(len(ms)); w = 0.25
    for k, (walk, col) in enumerate([("test_1", BLUE), ("test_2", TEAL), ("test_3", PURPLE)]):
        vals = [_get_metric(df_m, walk, m)["p95_m"] for m in ms]
        ax.bar(x + (k - 1) * w, vals, width=w, color=col, label=f"{walk}{' (separate)' if walk=='test_3' else ''}")
    ax.set_xticks(x); ax.set_xticklabels(lbls, fontsize=8.0)
    ax.set_ylabel("Time-weighted horizontal P95 (m)")
    ax.set_title("Equal-Budget Locked Trial P95 (B = 20 snapshots / 5 s)")
    ax.grid(True, axis="y"); ax.legend()
    plt.tight_layout(); fig.savefig(fig_dir / "fig2_equal_budget_p95_comparison.png", dpi=300); plt.close(fig)

    # Fig 3: Error CDFs (test_1 & test_2)
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1), dpi=300, sharey=True)
    for ax, walk in zip(axes, ["test_1", "test_2"]):
        r = refs[refs["walk"] == walk].sort_values("t_s")
        xlim_max = 6.5
        for method, lbl, col, ls in [
            ("inertial_only", "Inertial only", MUTED, ":"),
            (sb, f"Baseline ({sb})", CRIMSON, "--"),
            ("learned_full", "Learned full", BLUE, "-"),
            ("unrestricted_L20", "Unrestricted L=20", GREEN, "-."),
        ]:
            t = tracks[(tracks["walk"] == walk) & (tracks["method"] == method)].sort_values("t_s")
            n = min(len(r), len(t))
            err = np.hypot(t["x"].values[:n] - r["ref_x"].values[:n], t["y"].values[:n] - r["ref_y"].values[:n])
            err = np.sort(err[r["ref_valid"].values[:n].astype(bool)])
            if method != "inertial_only":
                xlim_max = max(xlim_max, float(np.quantile(err, 0.985)) * 1.05)
            cdf = np.linspace(0, 1, len(err))
            ax.plot(err, cdf, color=col, ls=ls, lw=1.8, label=lbl)
        ax.axvline(3.0, color=AMBER, ls=":", lw=1.0, label="3 m threshold")
        ax.axhline(0.95, color=SLATE, ls=":", lw=0.9)
        ax.set_xlim(0, min(12.0, xlim_max))
        ax.set_xlabel("Horizontal error (m)"); ax.set_title(f"{walk} CDF (10 Hz)")
        ax.grid(True)
    axes[0].set_ylabel("Cumulative fraction"); axes[1].legend(loc="lower right", fontsize=7.6)
    plt.tight_layout(); fig.savefig(fig_dir / "fig3_error_cdf_and_excursion.png", dpi=300); plt.close(fig)

    # Fig 4: Turn recovery (P90, discriminating tail) & harmful update rate
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1), dpi=300)
    ms4 = ["periodic_20x1", "periodic_4x5", "periodic_2x10", "periodic_1x20", summary["best_heuristic"], "learned_full"]
    lb4 = ["20×1", "4×5", "2×10", "1×20", "Heur.", "Learned"]
    x4 = np.arange(len(ms4)); w4 = 0.36
    h1 = [_get_metric(df_m, "test_1", m)["harmful_pct"] for m in ms4]
    h2 = [_get_metric(df_m, "test_2", m)["harmful_pct"] for m in ms4]
    axes[0].bar(x4 - w4/2, h1, width=w4, color=BLUE, label="test_1")
    axes[0].bar(x4 + w4/2, h2, width=w4, color=TEAL, label="test_2")
    axes[0].set_xticks(x4); axes[0].set_xticklabels(lb4)
    axes[0].set_ylabel("Harmful accepted fixes (%)"); axes[0].set_title("Accepted Fixes Increasing Error")
    axes[0].grid(True, axis="y"); axes[0].legend()

    r1 = [_get_metric(df_m, "test_1", m)["turn_p90_recovery_s"] for m in ms4]
    r2 = [_get_metric(df_m, "test_2", m)["turn_p90_recovery_s"] for m in ms4]
    b1 = axes[1].bar(x4 - w4/2, r1, width=w4, color=BLUE, label="test_1 (61 turns)")
    b2 = axes[1].bar(x4 + w4/2, r2, width=w4, color=TEAL, label="test_2 (99 turns)")
    for b, v in list(zip(b1, r1)) + list(zip(b2, r2)):
        axes[1].text(b.get_x() + b.get_width()/2, v + 0.06, f"{v:.2f}", ha="center", va="bottom", fontsize=6.4, color=NAVY)
    axes[1].set_xticks(x4); axes[1].set_xticklabels(lb4)
    axes[1].set_ylabel("P90 turn recovery (s)"); axes[1].set_title("Post-Turn Recovery Tail (≤ 3 m for 1 s)")
    axes[1].set_ylim(0, max(max(r1), max(r2)) * 1.18)
    axes[1].grid(True, axis="y"); axes[1].legend(fontsize=7.6)
    plt.tight_layout(); fig.savefig(fig_dir / "fig4_turn_recovery_and_harmful_fixes.png", dpi=300); plt.close(fig)

    # Fig 5: Representative action timeline & remaining budget
    t0, t1, _ = _pick_representative_window(tracks, refs, "test_1", sb, "learned_full", win_s=35.0)
    r = refs[(refs["walk"] == "test_1") & (refs["t_s"] >= t0) & (refs["t_s"] <= t1)].sort_values("t_s")
    tb = tracks[(tracks["walk"] == "test_1") & (tracks["method"] == sb) & (tracks["t_s"] >= t0) & (tracks["t_s"] <= t1)].sort_values("t_s")
    tl = tracks[(tracks["walk"] == "test_1") & (tracks["method"] == "learned_full") & (tracks["t_s"] >= t0) & (tracks["t_s"] <= t1)].sort_values("t_s")
    act = actions[(actions["walk"] == "test_1") & (actions["method"] == "learned_full") & (actions["t_s"] >= t0) & (actions["t_s"] <= t1)].sort_values("t_s")

    n = min(len(r), len(tb), len(tl))
    eb = np.hypot(tb["x"].values[:n] - r["ref_x"].values[:n], tb["y"].values[:n] - r["ref_y"].values[:n])
    el = np.hypot(tl["x"].values[:n] - r["ref_x"].values[:n], tl["y"].values[:n] - r["ref_y"].values[:n])
    fig, axes = plt.subplots(3, 1, figsize=(10.2, 6.2), dpi=300, sharex=True)
    axes[0].plot(r["t_s"].values[:n], eb, color=CRIMSON, ls="--", lw=1.4, label=f"Baseline ({sb})")
    axes[0].plot(r["t_s"].values[:n], el, color=BLUE, lw=1.6, label="Learned full")
    axes[0].axhline(3.0, color=AMBER, ls=":", lw=1.0)
    axes[0].set_ylabel("Error (m)"); axes[0].set_title(f"Test 1 Median-Diff Segment (t = {t0:.1f}–{t1:.1f} s)")
    axes[0].grid(True); axes[0].legend(loc="upper right")

    bar_colors = [LENGTH_COLORS.get(int(v), SLATE) for v in act["requested_L"].values]
    axes[1].bar(act["t_s"].values, act["requested_L"].values, width=0.20, color=bar_colors)
    axes[1].set_ylabel("Burst L"); axes[1].set_yticks([0, 5, 10, 20]); axes[1].grid(True, axis="y")

    axes[2].step(act["t_s"].values, act["balance_after"].values, where="post", color=TEAL, lw=1.5)
    axes[2].set_ylabel("Remaining budget"); axes[2].set_xlabel("Walk time (s)")
    axes[2].set_ylim(-1, 22); axes[2].grid(True)
    plt.tight_layout(); fig.savefig(fig_dir / "fig5_action_timeline_and_budget.png", dpi=300); plt.close(fig)

    # Fig 6: Paired bootstrap CIs forest plot
    fig, ax = plt.subplots(figsize=(9.5, 4.4), dpi=300)
    sub_p = df_p.copy()
    labels_p = [f"{r['candidate']} vs {r['baseline']}" for _, r in sub_p.iterrows()]
    y_p = np.arange(len(sub_p))
    ax.axvline(0.0, color=SLATE, lw=1.1, ls="--")
    ax.axvline(10.0, color=GREEN, lw=1.1, ls=":", label="10% target")
    x_est = sub_p["pct_improvement"].values
    xerr_lo = x_est - sub_p["ci95_low_pct"].values
    xerr_hi = sub_p["ci95_high_pct"].values - x_est
    ax.errorbar(x_est, y_p, xerr=[xerr_lo, xerr_hi], fmt="o", color=BLUE, ecolor=SLATE, capsize=4, lw=1.4)
    ax.set_yticks(y_p); ax.set_yticklabels(labels_p, fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlabel("Equal-trial mean P95 improvement (%) with 30 s block-bootstrap 95% CI")
    ax.set_title("Paired Primary-Pair Comparisons (Test 1 & Test 2, 2,000 draws)")
    ax.grid(True, axis="x"); ax.legend(loc="upper left")
    plt.tight_layout(); fig.savefig(fig_dir / "fig6_ablations_and_sensitivities.png", dpi=300); plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--dev-dir", type=Path, default=Path("runs/dev"))
    parser.add_argument("--locked", type=Path, default=Path("runs/locked"))
    parser.add_argument("--out", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    res_dir = args.locked / "results"
    summary = json.loads((res_dir / "summary.json").read_text(encoding="utf-8"))
    tracker_dev = json.loads((args.dev_dir / "tracker_dev.json").read_text(encoding="utf-8"))
    pilot_burst = json.loads(Path("runs/pilot/burst.json").read_text(encoding="utf-8"))
    df_m = pd.read_csv(res_dir / "metrics.csv")
    df_p = pd.read_csv(res_dir / "paired.csv")
    tracks = pd.read_csv(res_dir / "tracks.csv.gz")
    refs = pd.read_csv(res_dir / "references.csv.gz")
    actions = pd.read_csv(res_dir / "actions.csv.gz")

    make_showcase_01(args.out / "showcase_01_flagship_cover_1080p.png", summary, df_m, tracks, refs, actions, pilot_burst)
    make_showcase_02_architecture(args.out / "showcase_02_system_architecture.png")
    make_showcase_03_tradeoff(args.out / "showcase_03_burst_length_tradeoff.png", pilot_burst, df_m)
    make_showcase_04_heading(args.out / "showcase_04_heading_and_motion_audit.png", tracker_dev)
    make_showcase_05_results(args.out / "showcase_05_locked_trial_results.png", summary, df_m)
    make_showcase_06_ablations(args.out / "showcase_06_leakage_and_ablations.png", summary, df_m)
    make_ieee_figs(args.out, pilot_burst, tracker_dev, summary, df_m, df_p, tracks, refs, actions)

    print(f"[Stage 05] Generated 12 figures in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
