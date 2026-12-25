"""Stage 06: render silent 60-second 1920x1080 replay video, looping preview GIF, and static fallback.

Storyboard:
  0–8 s   Research question, warehouse setting, and strict equal-budget rule
  8–33 s  Synchronized replay on median-diff segment (true XY, baseline, learned, burst timeline, budget)
  33–45 s Equal-budget locked trial results (Test 1, Test 2, Test 3 separate)
  45–54 s Labeled failure case (worst sustained P95 window on Test 1)
  54–60 s Conclusion, honest scope boundary, and credits
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

NAVY = "#0F172A"
SLATE = "#334155"
MUTED = "#64748B"
BG = "#F8FAFC"
BLUE = "#1D4ED8"
TEAL = "#0F766E"
CRIMSON = "#B91C1C"
AMBER = "#B45309"
PURPLE = "#6D28D9"
LENGTH_COLORS = {0: "#CBD5E1", 1: "#0EA5E9", 5: "#0F766E", 10: "#D97706", 20: "#B91C1C"}

FPS = 15
TOTAL_S = 60
TOTAL_FRAMES = FPS * TOTAL_S


def _pick_window(tracks: pd.DataFrame, refs: pd.DataFrame, walk: str, base_m: str, cand_m: str, win_s: float, mode: str) -> tuple[float, float]:
    r = refs[refs["walk"] == walk].sort_values("t_s")
    tb = tracks[(tracks["walk"] == walk) & (tracks["method"] == base_m)].sort_values("t_s")
    tc = tracks[(tracks["walk"] == walk) & (tracks["method"] == cand_m)].sort_values("t_s")
    n = min(len(r), len(tb), len(tc))
    r = r.iloc[:n]; tb = tb.iloc[:n]; tc = tc.iloc[:n]
    eb = np.hypot(tb["x"].values - r["ref_x"].values, tb["y"].values - r["ref_y"].values)
    ec = np.hypot(tc["x"].values - r["ref_x"].values, tc["y"].values - r["ref_y"].values)
    valid = r["ref_valid"].values.astype(bool)
    t_arr = r["t_s"].values
    step = max(1, int(round(win_s / 0.1)))
    cands = []
    for i0 in range(0, n - step, max(1, step // 4)):
        if valid[i0:i0 + step].mean() < 0.95:
            continue
        if mode == "median_diff":
            cands.append((float(np.mean(eb[i0:i0 + step] - ec[i0:i0 + step])), float(t_arr[i0]), float(t_arr[i0 + step - 1])))
        else:
            cands.append((float(np.quantile(ec[i0:i0 + step], 0.95)), float(t_arr[i0]), float(t_arr[i0 + step - 1])))
    if mode == "median_diff":
        med = float(np.median([c[0] for c in cands]))
        best = min(cands, key=lambda c: abs(c[0] - med))
    else:
        best = max(cands, key=lambda c: c[0])
    return best[1], best[2]


def _fig_to_rgb(fig: plt.Figure) -> np.ndarray:
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    return buf[:, :, :3].copy()


def _slide_intro(summary: dict, frame_t: float) -> np.ndarray:
    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor=NAVY)
    alpha_in = min(1.0, frame_t / 1.2)
    fig.text(0.08, 0.67, "TWENTY SNAPSHOTS", color="white", fontsize=44, fontweight="bold", alpha=alpha_in)
    fig.text(0.08, 0.56, "With twenty 5G channel snapshots every five seconds,\ncan a walking phone track its position better by choosing\nwhen to collect a burst and how long it should be?", color="#E2E8F0", fontsize=21, linespacing=1.45, alpha=alpha_in)
    fig.text(0.08, 0.34, "Protocol:   5 s block  ·  20 × 250 ms slots  ·  actions {0, 1, 5, 10, 20}  ·  exact DP budget\nData:       Fraunhofer IIS IPIN 2025 Track 7 (3.75 GHz, 100 MHz, 4 Rx × 43 taps, ~1,200 m² warehouse)\nClock:      Strict causal replay, zero lookahead, isolated ground truth", color="#94A3B8", fontsize=13.5, linespacing=1.7)
    fig.text(0.08, 0.08, "Mohamed Abuain  ·  University of Edinburgh", color="#64748B", fontsize=12)
    arr = _fig_to_rgb(fig)
    plt.close(fig)
    return arr


def _slide_results(summary: dict, df_m: pd.DataFrame) -> np.ndarray:
    sb = summary["strongest_locked_baseline"]
    pc = summary["primary_comparison"]
    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor=BG)
    fig.text(0.05, 0.91, "Equal-Budget Locked Trial Results  (B = 20 snapshots / 5 s)", fontsize=22, fontweight="bold", color=NAVY)
    fig.text(0.05, 0.865, f"Locked baseline ({sb}): {pc['baseline_mean_p95_m']:.2f} m mean P95   vs.   Learned full: {pc['candidate_mean_p95_m']:.2f} m   ({pc['pct_improvement']:+.1f}%, 95% CI [{pc['ci95_low_pct']:+.1f}%, {pc['ci95_high_pct']:+.1f}%])", fontsize=13, color=SLATE)

    methods = [
        ("periodic_20x1", "20×1"), ("periodic_4x5", "4×5"), ("periodic_2x10", "2×10"),
        ("periodic_1x20", "1×20"), ("random_4x5", "Rand 4×5"),
        (summary["best_heuristic"], "Best heur."), ("learned_full", "Learned"),
    ]
    axes = fig.subplots(1, 3, sharey=True)
    fig.subplots_adjust(left=0.09, right=0.96, top=0.79, bottom=0.14, wspace=0.12)
    for ax, walk, title in zip(axes, ["test_1", "test_2", "test_3"], ["Test 1 (Primary)", "Test 2 (Primary)", "Test 3 (Separate)"]):
        vals = []
        cs = []
        for m, _ in methods:
            row = df_m[(df_m["walk"] == walk) & (df_m["method"] == m) & (df_m["budget"] == 20) & (np.isclose(df_m["block_offset_s"], 0.0)) & (np.isclose(df_m["delivery_delay_s"], 0.0)) & (df_m["fixed_gain"] < 0)].iloc[0]
            vals.append(float(row["p95_m"]))
            cs.append(CRIMSON if m == sb else (BLUE if m == "learned_full" else "#64748B"))
        y = np.arange(len(methods))
        bars = ax.barh(y, vals, color=cs, height=0.62)
        for b, v in zip(bars, vals):
            ax.text(v + 0.1, b.get_y() + b.get_height()/2, f"{v:.2f} m", va="center", fontsize=10, color=NAVY)
        ax.set_yticks(y); ax.set_yticklabels([l for _, l in methods], fontsize=11)
        ax.invert_yaxis(); ax.set_title(title, fontsize=13, fontweight="bold", color=NAVY, pad=10)
        ax.set_xlabel("Time-Weighted P95 (m)", fontsize=11); ax.grid(True, axis="x"); ax.set_xlim(0, max(vals) * 1.28)
    arr = _fig_to_rgb(fig)
    plt.close(fig)
    return arr


def _slide_outro(summary: dict) -> np.ndarray:
    pc = summary["primary_comparison"]
    status = "10% target reached" if summary["target_10pct_reached"] else "10% target NOT reached"
    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor=NAVY)
    fig.text(0.08, 0.72, "Summary & Scope", color="white", fontsize=34, fontweight="bold")
    fig.text(0.08, 0.56, f"•  Strongest locked baseline: {summary['strongest_locked_baseline']} ({pc['baseline_mean_p95_m']:.2f} m mean P95)\n"
                         f"•  Learned scheduler (HistGBR): {pc['candidate_mean_p95_m']:.2f} m ({pc['pct_improvement']:+.1f}%) — {status}\n"
                         f"•  Hindsight primary winner: {summary['hindsight_winner_primary_mean']} ({summary['hindsight_means_primary_p95'][summary['hindsight_winner_primary_mean']]:.2f} m)",
             color="#E2E8F0", fontsize=18.5, linespacing=1.65)
    fig.text(0.08, 0.30, "Scope limit: offline causal replay in one warehouse using network-side 5G CIR recordings.\nDoes not measure phone battery draw, airtime overhead, real network scheduling, or on-device latency.", color="#94A3B8", fontsize=13.5, linespacing=1.6)
    fig.text(0.08, 0.12, "Mohamed Abuain  ·  University of Edinburgh\nDataset: A. Eidloth et al., IPIN2025 Challenge Track 7, Fraunhofer IIS, 2025 (CC BY-SA 4.0)", color="#CBD5E1", fontsize=13, linespacing=1.6)
    arr = _fig_to_rgb(fig)
    plt.close(fig)
    return arr


def _render_replay_segment(
    pipe,
    gif_frames: list[Image.Image] | None,
    r: pd.DataFrame,
    tb: pd.DataFrame,
    tl: pd.DataFrame,
    act: pd.DataFrame,
    sb: str,
    title: str,
    n_video_frames: int,
    t0: float,
    t1: float,
    accent_color: str,
    fallback_path: Path | None = None,
) -> None:
    n = min(len(r), len(tb), len(tl))
    ts = r["t_s"].values[:n]
    rx, ry = r["ref_x"].values[:n], r["ref_y"].values[:n]
    bx, by = tb["x"].values[:n], tb["y"].values[:n]
    lx, ly = tl["x"].values[:n], tl["y"].values[:n]
    eb = np.hypot(bx - rx, by - ry)
    el = np.hypot(lx - rx, ly - ry)

    pad = 1.8
    xlim = (float(min(rx.min(), bx.min(), lx.min())) - pad, float(max(rx.max(), bx.max(), lx.max())) + pad)
    ylim = (float(min(ry.min(), by.min(), ly.min())) - pad, float(max(ry.max(), by.max(), ly.max())) + pad)
    ymax_err = max(4.5, float(max(eb.max(), el.max())) * 1.15)

    for k in range(n_video_frames):
        frac = k / max(1, n_video_frames - 1)
        t_cur = t0 + frac * (t1 - t0)
        idx = max(1, int(np.searchsorted(ts, t_cur, side="right")))
        idx = min(idx, n)

        fig = plt.figure(figsize=(16, 9), dpi=120, facecolor=BG)
        fig.text(0.04, 0.93, title, fontsize=17, fontweight="bold", color=NAVY)
        fig.text(0.76, 0.93, f"t = {t_cur:6.1f} s   ({t_cur - t0:4.1f} / {t1 - t0:.0f} s)", fontsize=14, color=SLATE, fontweight="bold")

        # Map axis (preserved aspect ratio, identical limits)
        ax_map = fig.add_axes([0.04, 0.14, 0.56, 0.74], facecolor="white")
        ax_map.plot(rx[:idx], ry[:idx], color=NAVY, lw=2.5, label="Reference walk", zorder=2)
        ax_map.plot(bx[:idx], by[:idx], color=CRIMSON, lw=1.9, ls="--", label=f"Baseline ({sb})", zorder=3)
        ax_map.plot(lx[:idx], ly[:idx], color=BLUE, lw=2.2, label="Learned scheduler", zorder=4)
        ax_map.scatter([rx[idx - 1]], [ry[idx - 1]], s=90, color=NAVY, zorder=6)
        ax_map.scatter([bx[idx - 1]], [by[idx - 1]], s=80, color=CRIMSON, marker="x", lw=2.5, zorder=6)
        ax_map.scatter([lx[idx - 1]], [ly[idx - 1]], s=85, color=BLUE, edgecolors="white", zorder=7)
        ax_map.set_xlim(xlim); ax_map.set_ylim(ylim)
        ax_map.set_aspect("equal", adjustable="box")
        ax_map.set_xlabel("Local X (m)", fontsize=11); ax_map.set_ylabel("Local Y (m)", fontsize=11)
        ax_map.grid(True, color="#E2E8F0")
        ax_map.legend(loc="upper right", fontsize=9.5, framealpha=0.95)

        # Right column: live error + burst timeline + remaining budget
        ax_err = fig.add_axes([0.65, 0.61, 0.31, 0.27], facecolor="white")
        ax_err.plot(ts[:idx], eb[:idx], color=CRIMSON, ls="--", lw=1.5, label="Baseline")
        ax_err.plot(ts[:idx], el[:idx], color=BLUE, lw=1.8, label="Learned")
        ax_err.axhline(3.0, color=AMBER, ls=":", lw=1.1)
        ax_err.set_xlim(t0, t1); ax_err.set_ylim(0, ymax_err)
        ax_err.set_ylabel("Error (m)", fontsize=10); ax_err.set_title("Instantaneous Horizontal Error", fontsize=11, color=NAVY)
        ax_err.grid(True, color="#E2E8F0"); ax_err.legend(loc="upper right", fontsize=8.5)

        act_sub = act[act["t_s"] <= t_cur]
        ax_b = fig.add_axes([0.65, 0.36, 0.31, 0.18], facecolor="white")
        if not act_sub.empty:
            cols = [LENGTH_COLORS.get(int(v), SLATE) for v in act_sub["requested_L"].values]
            ax_b.bar(act_sub["t_s"].values, act_sub["requested_L"].values, width=0.22, color=cols)
        ax_b.set_xlim(t0, t1); ax_b.set_ylim(0, 22); ax_b.set_yticks([0, 5, 10, 20])
        ax_b.set_ylabel("Burst L", fontsize=10); ax_b.set_title("Learned Burst Choices (snapshots)", fontsize=11, color=NAVY)
        ax_b.grid(True, axis="y", color="#E2E8F0")

        ax_rem = fig.add_axes([0.65, 0.14, 0.31, 0.15], facecolor="white")
        if not act_sub.empty:
            ax_rem.step(act_sub["t_s"].values, act_sub["balance_after"].values, where="post", color=TEAL, lw=2.0)
        ax_rem.set_xlim(t0, t1); ax_rem.set_ylim(-1, 22)
        ax_rem.set_ylabel("Left", fontsize=10); ax_rem.set_xlabel("Walk time (s)", fontsize=10)
        ax_rem.set_title("Remaining 5 s Block Budget", fontsize=11, color=NAVY)
        ax_rem.grid(True, color="#E2E8F0")

        # Bottom progress accent bar
        fig.add_axes([0.04, 0.045, 0.92 * frac, 0.012], facecolor=accent_color).axis("off")

        rgb = _fig_to_rgb(fig)
        plt.close(fig)
        pipe.stdin.write(rgb.tobytes())
        if gif_frames is not None and k % 5 == 0 and len(gif_frames) < 40:
            gif_frames.append(Image.fromarray(rgb).resize((720, 405), Image.Resampling.LANCZOS))
        if fallback_path is not None and k == int(0.65 * n_video_frames):
            Image.fromarray(rgb).save(fallback_path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--locked", type=Path, default=Path("runs/locked"))
    parser.add_argument("--out", type=Path, default=Path("docs/video"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    res_dir = args.locked / "results"
    summary = json.loads((res_dir / "summary.json").read_text(encoding="utf-8"))
    df_m = pd.read_csv(res_dir / "metrics.csv")
    tracks = pd.read_csv(res_dir / "tracks.csv.gz")
    refs = pd.read_csv(res_dir / "references.csv.gz")
    actions = pd.read_csv(res_dir / "actions.csv.gz")
    sb = summary["strongest_locked_baseline"]

    t0_rep, t1_rep = _pick_window(tracks, refs, "test_1", sb, "learned_full", win_s=30.0, mode="median_diff")
    t0_fail, t1_fail = _pick_window(tracks, refs, "test_1", sb, "learned_full", win_s=25.0, mode="failure")

    mp4_path = args.out / "replay.mp4"
    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", "1920x1080", "-pix_fmt", "rgb24", "-r", str(FPS),
        "-i", "-", "-an", "-c:v", "libx264", "-preset", "medium",
        "-crf", "22", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    gif_frames: list[Image.Image] = []

    try:
        # 0–8 s: Intro (120 frames)
        intro_cache = _slide_intro(summary, 2.0)
        for k in range(8 * FPS):
            frame = _slide_intro(summary, k / FPS) if k < int(1.3 * FPS) else intro_cache
            proc.stdin.write(frame.tobytes())

        # 8–33 s: Representative replay (375 frames)
        r_rep = refs[(refs["walk"] == "test_1") & (refs["t_s"] >= t0_rep) & (refs["t_s"] <= t1_rep)].sort_values("t_s")
        tb_rep = tracks[(tracks["walk"] == "test_1") & (tracks["method"] == sb) & (tracks["t_s"] >= t0_rep) & (tracks["t_s"] <= t1_rep)].sort_values("t_s")
        tl_rep = tracks[(tracks["walk"] == "test_1") & (tracks["method"] == "learned_full") & (tracks["t_s"] >= t0_rep) & (tracks["t_s"] <= t1_rep)].sort_values("t_s")
        a_rep = actions[(actions["walk"] == "test_1") & (actions["method"] == "learned_full") & (actions["t_s"] >= t0_rep) & (actions["t_s"] <= t1_rep)].sort_values("t_s")
        _render_replay_segment(
            proc, gif_frames, r_rep, tb_rep, tl_rep, a_rep, sb,
            f"Test 1  ·  Representative Segment (Median Paired Difference, t = {t0_rep:.0f}–{t1_rep:.0f} s)",
            25 * FPS, t0_rep, t1_rep, BLUE, fallback_path=args.out / "fallback.png",
        )

        # 33–45 s: Locked trial results (180 frames)
        res_frame = _slide_results(summary, df_m)
        for _ in range(12 * FPS):
            proc.stdin.write(res_frame.tobytes())

        # 45–54 s: Labeled failure case (135 frames)
        r_f = refs[(refs["walk"] == "test_1") & (refs["t_s"] >= t0_fail) & (refs["t_s"] <= t1_fail)].sort_values("t_s")
        tb_f = tracks[(tracks["walk"] == "test_1") & (tracks["method"] == sb) & (tracks["t_s"] >= t0_fail) & (tracks["t_s"] <= t1_fail)].sort_values("t_s")
        tl_f = tracks[(tracks["walk"] == "test_1") & (tracks["method"] == "learned_full") & (tracks["t_s"] >= t0_fail) & (tracks["t_s"] <= t1_fail)].sort_values("t_s")
        a_f = actions[(actions["walk"] == "test_1") & (actions["method"] == "learned_full") & (actions["t_s"] >= t0_fail) & (actions["t_s"] <= t1_fail)].sort_values("t_s")
        _render_replay_segment(
            proc, None, r_f, tb_f, tl_f, a_f, sb,
            f"Test 1  ·  Labeled Failure Case (Worst P95 Window, t = {t0_fail:.0f}–{t1_fail:.0f} s)",
            9 * FPS, t0_fail, t1_fail, CRIMSON,
        )

        # 54–60 s: Outro (90 frames)
        outro_frame = _slide_outro(summary)
        for _ in range(6 * FPS):
            proc.stdin.write(outro_frame.tobytes())
    finally:
        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg failed with exit code {ret}")

    gif_path = args.out / "preview.gif"
    gif_frames[0].save(gif_path, save_all=True, append_images=gif_frames[1:], duration=160, loop=0, optimize=True)
    print(f"[Stage 06] Saved {mp4_path} ({mp4_path.stat().st_size / 1e6:.2f} MB), {gif_path} ({gif_path.stat().st_size / 1e6:.2f} MB), and fallback.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
