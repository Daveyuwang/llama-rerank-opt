#!/usr/bin/env python3
# /// script
# requires-python = ">=3.9"
# dependencies = ["matplotlib>=3.8"]
# ///
"""Generate the three summary figures in docs/figures/ directly from recorded results/.

Usage:
    uv run scripts/make_figures.py
    python3 scripts/make_figures.py    # when matplotlib is already installed
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results"
OUT_DIR = REPO / "docs" / "figures"

# Colorblind-safe palette with distinct grayscale luminance
C_STOCK = "#7B8794"   # slate gray
C_SRV = "#4A90D9"     # mid blue (0001-0002)
C_PATCH = "#164E87"   # deep cobalt (0001-0004 / patched)
C_GRAPH = "#0E7C7B"   # teal (0001-0006 graph cache)
C_PAD = "#D95F02"     # warm orange (optional 0007 padding / fail marker)
C_VLLM = "#6A4C93"    # muted plum (vLLM reference)
C_CPU = "#A06CD5"     # soft violet (CPU)
C_FAIL = "#C0392B"    # crimson (decisive flip / broken)
C_GRID = "#E5E7EB"
C_TEXT = "#1F2937"
C_MUTED = "#4B5563"


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "DejaVu Sans", "Arial"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "axes.labelcolor": C_TEXT,
        "xtick.color": C_TEXT,
        "ytick.color": C_TEXT,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.2,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 250,
    })


def load_json(rel: str) -> dict:
    return json.loads((RESULTS / rel).read_text(encoding="utf-8"))


def clean_axes(ax, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, color=C_GRID, linewidth=0.7, linestyle="-", zorder=0)
    ax.set_axisbelow(True)


def fig1_cross_platform() -> None:
    """Three panels: RTX 5080 N=32 P95, Apple M5 Metal N=32 throughput gain, RTX 5080 N=1 CUDA Graph P95."""
    ab06_all = load_json("ab-holdout/ab-stock-all.json")["N32/all"]
    ab06_srv = load_json("ab-holdout/ab-stock-server.json")["N32/all"]
    ab06_vllm = load_json("ab-holdout/ab-stock-vllm.json")["N32/all"]
    ab4b_all = load_json("model-4b/ab-stock-all.json")["N32/all"]
    ab4b_vllm = load_json("model-4b/ab-stock-vllm.json")["N32/all"]

    m5_06 = load_json("apple-silicon/ab-06/ab-stock-patched.json")
    m5_4b = load_json("apple-silicon/ab-4b/ab-stock-patched.json")

    pad_06_nopad = load_json("padding-holdout/06-ab-all-nopad.json")["N1/all"]
    pad_06_pad = load_json("padding-holdout/06-ab-all-pad.json")["N1/all"]
    cold_06_p6 = load_json("patch-split/cold-06-ab-all-p6.json")["N1/all"]
    cold_06_p7 = load_json("patch-split/cold-06-ab-all-p7.json")["N1/all"]
    pad_4b_nopad = load_json("padding-holdout/4b-ab-all-nopad.json")["N1/all"]
    pad_4b_pad = load_json("padding-holdout/4b-ab-all-pad.json")["N1/all"]

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.45), gridspec_kw={"width_ratios": [1.28, 1.02, 1.02]})
    fig.subplots_adjust(left=0.055, right=0.985, top=0.84, bottom=0.19, wspace=0.27)

    # --- Left panel: RTX 5080 CUDA N=32 P95 latency ---
    ax = axes[0]
    clean_axes(ax, "y")
    x0 = np.array([0.0, 1.30])
    w = 0.255

    bars_06 = [
        (-1.5 * w, ab06_all["a_p95"], C_STOCK, "", "Stock"),
        (-0.5 * w, ab06_srv["b_p95"], C_SRV, f"+{ab06_srv['throughput_change']*100:.0f}%", "0001-0002"),
        (0.5 * w, ab06_all["b_p95"], C_PATCH, f"+{ab06_all['throughput_change']*100:.0f}%", "0001-0004"),
        (1.5 * w, ab06_vllm["b_p95"], C_VLLM, f"+{ab06_vllm['throughput_change']*100:.0f}%", "vLLM bf16"),
    ]
    for dx, val, col, note, lbl in bars_06:
        ax.bar(x0[0] + dx, val, width=w * 0.86, color=col, edgecolor="white", linewidth=0.5, label=lbl, zorder=3)
        top_txt = f"{val:.0f}\n({note})" if note else f"{val:.0f}"
        ax.text(x0[0] + dx, val + 15, top_txt, ha="center", va="bottom", fontsize=7.5, color=C_TEXT, linespacing=1.15)

    bars_4b = [
        (-1.0 * w, ab4b_all["a_p95"], C_STOCK, ""),
        (0.0 * w, ab4b_all["b_p95"], C_PATCH, f"+{ab4b_all['throughput_change']*100:.0f}%"),
        (1.0 * w, ab4b_vllm["b_p95"], C_VLLM, f"+{ab4b_vllm['throughput_change']*100:.0f}%"),
    ]
    for dx, val, col, note in bars_4b:
        ax.bar(x0[1] + dx, val, width=w * 0.86, color=col, edgecolor="white", linewidth=0.5, zorder=3)
        top_txt = f"{val:.0f}\n({note})" if note else f"{val:.0f}"
        ax.text(x0[1] + dx, val + 15, top_txt, ha="center", va="bottom", fontsize=7.5, color=C_TEXT, linespacing=1.15)

    ax.set_xticks(x0)
    ax.set_xticklabels(["Qwen3-0.6B", "Qwen3-4B"])
    ax.set_xlim(-0.58, 1.82)
    ax.set_ylabel("N=32 P95 latency (ms)")
    ax.set_ylim(0, 865)
    ax.set_title("RTX 5080 CUDA N=32 P95", pad=16)
    ax.legend(loc="upper left", ncol=2, columnspacing=0.9, handlelength=1.1, bbox_to_anchor=(0.0, 1.02))
    ax.text(0.5, -0.17, "Parentheses show throughput gain over stock", transform=ax.transAxes,
            ha="center", va="top", fontsize=7.8, color=C_MUTED)

    # --- Middle panel: Apple M5 Metal N=32 throughput gain (0001-0002) ---
    ax = axes[1]
    clean_axes(ax, "y")
    scopes = [("N32/metatool", "MetaTool"), ("N32/apibank", "APIBank"), ("N32/all", "All")]
    xm = np.arange(len(scopes))
    wm = 0.35
    v06 = [m5_06[k]["throughput_change"] * 100 for k, _ in scopes]
    v4b = [m5_4b[k]["throughput_change"] * 100 for k, _ in scopes]
    p95_06 = [m5_06[k]["p95_change"] * 100 for k, _ in scopes]
    p95_4b = [m5_4b[k]["p95_change"] * 100 for k, _ in scopes]

    ax.bar(xm - wm / 2, v06, width=wm * 0.88, color=C_SRV, edgecolor="white", linewidth=0.5, label="0.6B Q8_0", zorder=3)
    ax.bar(xm + wm / 2, v4b, width=wm * 0.88, color=C_PATCH, edgecolor="white", linewidth=0.5, label="4B Q8_0", zorder=3)
    for i in range(len(scopes)):
        ax.text(xm[i] - wm / 2, v06[i] + 5, f"+{v06[i]:.0f}%\n({p95_06[i]:.0f}%)",
                ha="center", va="bottom", fontsize=7.4, color=C_TEXT, linespacing=1.15)
        ax.text(xm[i] + wm / 2, v4b[i] + 5, f"+{v4b[i]:.0f}%\n({p95_4b[i]:.0f}%)",
                ha="center", va="bottom", fontsize=7.4, color=C_TEXT, linespacing=1.15)

    ax.set_xticks(xm)
    ax.set_xticklabels([lbl for _, lbl in scopes])
    ax.set_ylabel("Throughput gain over stock (%)")
    ax.set_ylim(0, 290)
    ax.set_title("Apple M5 Metal N=32 (0001-0002)", pad=16)
    ax.legend(loc="upper right", handlelength=1.1, bbox_to_anchor=(1.0, 1.02))
    ax.text(0.5, -0.17, "Parentheses show N=32 P95 change", transform=ax.transAxes,
            ha="center", va="top", fontsize=7.8, color=C_MUTED)

    # --- Right panel: RTX 5080 N=1 P95 CUDA Graph cache vs optional padding ---
    ax = axes[2]
    clean_axes(ax, "y")
    groups = ["0.6B\nrepeated", "0.6B\ncold once", "4B\nrepeated"]
    xg = np.arange(len(groups))
    wg = 0.25
    b_all = [pad_06_nopad["a_p95"], cold_06_p6["a_p95"], pad_4b_nopad["a_p95"]]
    b_p6 = [pad_06_nopad["b_p95"], cold_06_p6["b_p95"], pad_4b_nopad["b_p95"]]
    b_p7 = [pad_06_pad["b_p95"], cold_06_p7["b_p95"], pad_4b_pad["b_p95"]]

    ax.bar(xg - wg, b_all, width=wg * 0.88, color=C_STOCK, edgecolor="white", linewidth=0.5, label="0001-0004", zorder=3)
    ax.bar(xg, b_p6, width=wg * 0.88, color=C_GRAPH, edgecolor="white", linewidth=0.5, label="0001-0006", zorder=3)
    ax.bar(xg + wg, b_p7, width=wg * 0.88, color=C_PAD, edgecolor="white", linewidth=0.5, label="0001-0007", zorder=3)
    for i in range(len(groups)):
        ax.text(xg[i] - wg, b_all[i] + 0.7, f"{b_all[i]:.1f}", ha="center", va="bottom", fontsize=7.6, color=C_TEXT)
        ax.text(xg[i], b_p6[i] + 0.7, f"{b_p6[i]:.1f}", ha="center", va="bottom", fontsize=7.6, color=C_TEXT)
        ax.text(xg[i] + wg, b_p7[i] + 0.7, f"{b_p7[i]:.1f}", ha="center", va="bottom", fontsize=7.6, color=C_TEXT)

    ax.set_xticks(xg)
    ax.set_xticklabels(groups)
    ax.set_ylabel("N=1 P95 latency (ms)")
    ax.set_ylim(0, 41)
    ax.set_title("RTX 5080 N=1 CUDA Graph P95", pad=16)
    ax.legend(loc="upper left", ncol=2, columnspacing=0.8, handlelength=1.1, bbox_to_anchor=(0.0, 1.02))
    ax.text(0.5, -0.17, "Cache alone halves 0.6B P95; 0007 helps 0.6B only", transform=ax.transAxes,
            ha="center", va="top", fontsize=7.8, color=C_MUTED)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "cross-platform-rerank.png")
    plt.close(fig)


def parse_ncu_main() -> dict[tuple[str, str], dict[str, float]]:
    """Parse main-kernel median us and SM balance from results/profile/fa_ncu_summary.txt."""
    text = (RESULTS / "profile" / "fa_ncu_summary.txt").read_text(encoding="utf-8")
    out: dict[tuple[str, str], dict[str, float]] = {}
    row_re = re.compile(
        r"^(multiseq_prefix|short_causal|long_causal)\s+(stock|0003|all)\s+main\s+\d+\s*\|\s*"
        r"(\d+)\s+\d+\s+([\d.]+)\s*\|\s*[\d.]+\s+[\d.]+\s+([\d.]+)\s+[\d.]+\s+[\d.]+\s+[\d.]+\s*\|\s*"
        r"([\d.]+)\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+([\d.]+)\s+([\d.]+)"
    )
    for line in text.splitlines():
        m = row_re.match(line.strip())
        if m:
            shape, build = m.group(1), m.group(2)
            out[(shape, build)] = {
                "grid": float(m.group(3)),
                "us": float(m.group(4)),
                "l2_mb": float(m.group(5)),
                "sm_pct": float(m.group(6)),
                "sm_bal": float(m.group(7)),
                "inst_m": float(m.group(8)),
            }
    assert len(out) == 9, f"Expected 9 main-kernel rows in fa_ncu_summary.txt, got {len(out)}"
    return out


def fig2_kernels_and_padding() -> None:
    """Two panels: Nsight Compute FA kernel time & SM balance; concurrent mixed-load P95 padding tradeoff."""
    ncu = parse_ncu_main()
    mixed = load_json("graph-mixed-load/summary-0006-nocap.json")

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.55), gridspec_kw={"width_ratios": [1.14, 1.02]})
    fig.subplots_adjust(left=0.06, right=0.98, top=0.84, bottom=0.19, wspace=0.25)

    # --- Left panel: Nsight Compute FA main kernel time relative to stock ---
    ax = axes[0]
    clean_axes(ax, "y")
    shapes = [
        ("multiseq_prefix", "9 seqs with prefix\n(kv=2048)"),
        ("short_causal", "1 causal seq\n(kv=2048)"),
        ("long_causal", "1 causal seq\n(kv=8192)"),
    ]
    x = np.arange(len(shapes)) * 1.18
    w = 0.30
    rel_stock = [100.0 for _ in shapes]
    rel_0003 = [ncu[(s, "0003")]["us"] / ncu[(s, "stock")]["us"] * 100 for s, _ in shapes]
    rel_all = [ncu[(s, "all")]["us"] / ncu[(s, "stock")]["us"] * 100 for s, _ in shapes]

    ax.axhline(100, color="#94A3B8", linewidth=0.9, linestyle="--", zorder=1)
    ax.bar(x - w, rel_stock, width=w * 0.86, color=C_STOCK, edgecolor="white", linewidth=0.5, label="Stock", zorder=3)
    ax.bar(x, rel_0003, width=w * 0.86, color=C_SRV, edgecolor="white", linewidth=0.5, label="0003 skip masked", zorder=3)
    ax.bar(x + w, rel_all, width=w * 0.86, color=C_PATCH, edgecolor="white", linewidth=0.5, label="0003 and 0004 (whole tiles)", zorder=3)

    for i, (s, _) in enumerate(shapes):
        st = ncu[(s, "stock")]
        p3 = ncu[(s, "0003")]
        pa = ncu[(s, "all")]
        ax.text(x[i] - w, 102.5, f"{st['us']:.0f} \u03bcs\nSM {st['sm_bal']:.0f}%", ha="center", va="bottom",
                fontsize=7.0, color=C_MUTED, linespacing=1.18)
        ax.text(x[i], rel_0003[i] + 2.5, f"{p3['us']:.0f} \u03bcs\nSM {p3['sm_bal']:.0f}%", ha="center", va="bottom",
                fontsize=7.0, color=C_TEXT, linespacing=1.18)
        ax.text(x[i] + w, rel_all[i] + 2.5, f"{pa['us']:.0f} \u03bcs\nSM {pa['sm_bal']:.0f}%", ha="center", va="bottom",
                fontsize=7.0, color=C_TEXT, fontweight="bold", linespacing=1.18)

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in shapes])
    ax.set_xlim(-0.55, x[-1] + 0.55)
    ax.set_ylabel("FA main kernel time (% of stock)")
    ax.set_ylim(0, 146)
    ax.set_yticks([0, 20, 40, 60, 80, 100, 120])
    ax.set_title("RTX 5080 Nsight Compute FA attribution", pad=16)
    ax.legend(loc="upper left", ncol=3, columnspacing=0.9, handlelength=1.0, bbox_to_anchor=(-0.01, 1.02))
    ax.text(0.5, -0.18, "Labels show median kernel time and SM balance", transform=ax.transAxes,
            ha="center", va="top", fontsize=7.8, color=C_MUTED)

    # --- Right panel: Concurrent mixed load P95 (0001-0004 vs 0001-0006 vs 0001-0007) ---
    ax = axes[1]
    clean_axes(ax, "y")
    pts = [
        ("30", "8", "30/s\nN=8"),
        ("30", "32", "30/s\nN=32"),
        ("40", "8", "40/s\nN=8"),
        ("40", "32", "40/s\nN=32"),
    ]
    xm = np.arange(len(pts))
    wm = 0.25
    vA = [mixed[r]["pooled"]["A"][n]["p95_ms"] for r, n, _ in pts]
    vB = [mixed[r]["pooled"]["B"][n]["p95_ms"] for r, n, _ in pts]
    vC = [mixed[r]["pooled"]["C"][n]["p95_ms"] for r, n, _ in pts]

    ax.bar(xm - wm, vA, width=wm * 0.88, color=C_STOCK, edgecolor="white", linewidth=0.5, label="0001-0004", zorder=3)
    ax.bar(xm, vB, width=wm * 0.88, color=C_GRAPH, edgecolor="white", linewidth=0.5, label="0001-0006 (cache only)", zorder=3)
    ax.bar(xm + wm, vC, width=wm * 0.88, color=C_PAD, edgecolor="white", linewidth=0.5, label="0001-0007 (with padding)", zorder=3)

    for i in range(len(pts)):
        ax.text(xm[i] - wm, vA[i] + 18, f"{vA[i]:.0f}", ha="center", va="bottom", fontsize=7.5, color=C_MUTED)
        ax.text(xm[i], vB[i] + 18, f"{vB[i]:.0f}", ha="center", va="bottom", fontsize=7.5, color=C_TEXT, fontweight="bold")
        delta = (vC[i] - vB[i]) / vB[i] * 100
        ax.text(xm[i] + wm, vC[i] + 18, f"{vC[i]:.0f}\n(+{delta:.0f}%)", ha="center", va="bottom",
                fontsize=7.3, color=C_FAIL if delta > 10 else C_TEXT, linespacing=1.15)

    ax.set_xticks(xm)
    ax.set_xticklabels([lbl for _, _, lbl in pts])
    ax.set_ylabel("Pooled P95 latency (ms)")
    ax.set_ylim(0, 1280)
    ax.set_title("Concurrent mixed load (0.6B no cache cap)", pad=16)
    ax.legend(loc="upper left", handlelength=1.1, bbox_to_anchor=(0.0, 1.02))
    ax.text(0.5, -0.18, "Parentheses show 0007 P95 change vs 0001-0006", transform=ax.transAxes,
            ha="center", va="top", fontsize=7.8, color=C_MUTED)

    fig.savefig(OUT_DIR / "kernels-and-padding.png")
    plt.close(fig)


def fig3_edge_quant_thermal() -> None:
    """Left: 0.6B cross-platform quantization Kendall tau_b & decisive flips; Right: M5 300s fanless thermal curve."""
    q_cuda = {
        "Q8_0 / F16 KV": load_json("quant/matrix/acc-patched-c1-c2.json")["results"]["N32/all"],
        "Q8_0 / q8_0 KV": load_json("quant/matrix/acc-patched-c1-c5.json")["results"]["N32/all"],
        "Q4_K_M (no imatrix)": load_json("edge/edge-ctl/acc-q4kmctl8.json")["results"]["N32/all"],
        "Q4_K_M (imatrix)": load_json("quant/matrix/acc-patched-c1-c3.json")["results"]["N32/all"],
        "IQ4_XS (imatrix)": load_json("quant/matrix/acc-patched-c1-c4.json")["results"]["N32/all"],
        "Q8_0 / q4_0 KV": load_json("quant/matrix/acc-patched-c1-c6.json")["results"]["N32/all"],
    }
    e_m5 = load_json("apple-silicon/edge-06/summary.json")["configs"]
    q_m5 = {
        "Q8_0 / F16 KV": e_m5["metal-patch-q8"]["accuracy"]["results"]["N32/all"],
        "Q8_0 / q8_0 KV": e_m5["metal-patch-q8kv"]["accuracy"]["results"]["N32/all"],
        "Q4_K_M (no imatrix)": e_m5["metal-patch-q4ctl"]["accuracy"]["results"]["N32/all"],
        "Q4_K_M (imatrix)": e_m5["metal-patch-q4km"]["accuracy"]["results"]["N32/all"],
        "IQ4_XS (imatrix)": e_m5["metal-patch-iq4xs"]["accuracy"]["results"]["N32/all"],
        "Q8_0 / q4_0 KV": None,
    }
    m5_cpu = e_m5["cpu-patch-q8"]["accuracy"]["results"]["N32/all"]

    fp_q8 = load_json("apple-silicon/power/patch-06-q8/power.json")["memory"]["footprint_peak_mib"] / 1024
    fp_q8kv = load_json("apple-silicon/power/patch-06-q8kv/power.json")["memory"]["footprint_peak_mib"] / 1024
    fp_drop = (fp_q8kv - fp_q8) / fp_q8 * 100

    th_stock = load_json("apple-silicon/thermal/stock-06/power.json")
    th_patch = load_json("apple-silicon/thermal/patch-06/power.json")

    fig = plt.figure(figsize=(13.2, 4.85))
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.18, 1.12], wspace=0.24, left=0.14, right=0.98, top=0.88, bottom=0.13)

    # --- Left panel: Cross-platform quantization accuracy ---
    ax = fig.add_subplot(outer[0])
    clean_axes(ax, "x")
    labels = list(q_cuda.keys())
    y = np.arange(len(labels))[::-1]
    h = 0.35

    for idx, lbl in enumerate(labels):
        yi = y[idx]
        rc = q_cuda[lbl]
        rm = q_m5[lbl]
        tau_c = rc["kendall_tau_b"]
        dec_c = rc["decisive_flips"]
        col_c = C_FAIL if dec_c > 0 else C_PATCH

        if rm is not None:
            tau_m = rm["kendall_tau_b"]
            dec_m = rm["decisive_flips"]
            col_m = "#E67E22" if dec_m > 0 else C_GRAPH
            ax.barh(yi + h / 2, tau_c, height=h * 0.88, color=col_c, edgecolor="white", linewidth=0.5, zorder=3)
            ax.barh(yi - h / 2, tau_m, height=h * 0.88, color=col_m, edgecolor="white", linewidth=0.5, zorder=3)
            txt_c = f"{tau_c:.3f} ({dec_c} flip)" if dec_c > 0 else f"{tau_c:.3f}"
            txt_m = f"{tau_m:.3f} ({dec_m} flip)" if dec_m > 0 else f"{tau_m:.3f}"
            ax.text(tau_c + 0.015, yi + h / 2, txt_c, va="center", ha="left",
                    fontsize=7.4, color=C_FAIL if dec_c > 0 else C_TEXT,
                    fontweight="bold" if dec_c > 0 else "normal")
            ax.text(tau_m + 0.015, yi - h / 2, txt_m, va="center", ha="left",
                    fontsize=7.4, color=C_FAIL if dec_m > 0 else C_TEXT,
                    fontweight="bold" if dec_m > 0 else "normal")
        else:
            ax.barh(yi, tau_c, height=h * 0.95, color=C_FAIL, edgecolor="white", linewidth=0.5, zorder=3)
            ax.text(tau_c + 0.015, yi, f"{tau_c:.3f} ({dec_c} decisive flips)", va="center", ha="left",
                    fontsize=7.5, color=C_FAIL, fontweight="bold")

    # Place M5 footprint labels cleanly inside the teal Metal bars (zero overlap with other bars)
    ax.text(0.03, y[0] - h / 2, f"M5 footprint {fp_q8:.1f} GiB", va="center", ha="left",
            fontsize=7.3, color="white", fontweight="bold", zorder=4)
    ax.text(0.03, y[1] - h / 2, f"M5 footprint {fp_q8kv:.1f} GiB ({fp_drop:.0f}%)", va="center", ha="left",
            fontsize=7.3, color="white", fontweight="bold", zorder=4)

    # M5 CPU diamond marker on Q8_0 / F16 KV row
    ax.scatter([m5_cpu["kendall_tau_b"]], [y[0] - h / 2], marker="D", s=34, color=C_CPU, edgecolor="white",
               linewidth=0.7, zorder=5)

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 1.26)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel(r"N=32 rank correlation vs F16 reference (Kendall $\tau_b$)")
    ax.set_title("0.6B quantization accuracy (CUDA and M5)", pad=12)

    handles = [
        mpatches.Patch(color=C_PATCH, label="CUDA pass"),
        mpatches.Patch(color=C_GRAPH, label="M5 Metal pass"),
        mpatches.Patch(color=C_FAIL, label="CUDA fail"),
        mpatches.Patch(color="#E67E22", label="M5 Metal fail"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor=C_CPU, markersize=6, label="M5 CPU pass"),
    ]
    ax.legend(handles=handles, loc="lower right", ncol=2, columnspacing=0.8, handlelength=1.0,
              fontsize=7.4, facecolor="white", frameon=True, edgecolor=C_GRID)

    # --- Right panel: Stacked M5 300s thermal curves (Power top, Throughput bottom) ---
    right = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1], hspace=0.14)
    ax_p = fig.add_subplot(right[0])
    ax_t = fig.add_subplot(right[1], sharex=ax_p)
    clean_axes(ax_p, "y")
    clean_axes(ax_t, "y")

    def extract_series(data: dict):
        xs, ws, dps = [], [], []
        heavy_x = None
        for b in data["timeline"]:
            mid = 0.5 * (b["start_s"] + b["end_s"])
            dur = b["end_s"] - b["start_s"]
            xs.append(mid)
            ws.append(b["w"])
            dps.append(b["requests"] * 32.0 / dur)
            pres = b.get("pressure") or {}
            if heavy_x is None and pres.get("Heavy", 0) > 0:
                tot = sum(pres.values())
                heavy_x = b["start_s"] + dur * (1.0 - pres["Heavy"] / tot)
        return np.array(xs), np.array(ws), np.array(dps), heavy_x

    xs_s, ws_s, dps_s, heavy_s = extract_series(th_stock)
    xs_p, ws_p, dps_p, heavy_p = extract_series(th_patch)

    for sub in (ax_p, ax_t):
        sub.axvspan(240, 301, color="#F1F5F9", zorder=0)

    ax_p.plot(xs_s, ws_s, color=C_STOCK, linewidth=1.9, linestyle="--", marker="o", markersize=2.8, label="Stock (0.6B Q8_0)")
    ax_p.plot(xs_p, ws_p, color=C_PATCH, linewidth=2.1, linestyle="-", marker="s", markersize=2.8, label="Patched (0001-0002)")
    ax_p.axvline(heavy_s, color=C_STOCK, linewidth=0.95, linestyle=":", zorder=1)
    ax_p.axvline(heavy_p, color=C_PATCH, linewidth=0.95, linestyle=":", zorder=1)
    ax_p.text(heavy_s - 3, 18.8, f"Stock Heavy\n({heavy_s:.0f} s)", fontsize=7.2, color=C_MUTED, ha="right", va="top")
    ax_p.text(heavy_p + 3, 18.8, f"Patched Heavy\n({heavy_p:.0f} s)", fontsize=7.2, color=C_PATCH, ha="left", va="top")
    ax_p.text(270, 18.5, "Settled\nminute", fontsize=7.3, color=C_MUTED, ha="center", va="top")
    ax_p.set_ylabel("SoC power (W)")
    ax_p.set_ylim(7.5, 19.6)
    ax_p.set_title("Apple M5 300 s sustained fanless run (0.6B Q8_0)", pad=12)
    ax_p.legend(loc="lower left", handlelength=1.8, fontsize=7.9)
    plt.setp(ax_p.get_xticklabels(), visible=False)

    ax_t.plot(xs_s, dps_s, color=C_STOCK, linewidth=1.9, linestyle="--", marker="o", markersize=2.8)
    ax_t.plot(xs_p, dps_p, color=C_PATCH, linewidth=2.1, linestyle="-", marker="s", markersize=2.8)
    ax_t.axvline(heavy_s, color=C_STOCK, linewidth=0.95, linestyle=":", zorder=1)
    ax_t.axvline(heavy_p, color=C_PATCH, linewidth=0.95, linestyle=":", zorder=1)

    s_dur = th_stock["timeline"][-1]["end_s"] - 240.0
    p_dur = th_patch["timeline"][-1]["end_s"] - 240.0
    s_mean = sum(b["requests"] * 32 for b in th_stock["timeline"] if b["start_s"] >= 240) / s_dur
    p_mean = sum(b["requests"] * 32 for b in th_patch["timeline"] if b["start_s"] >= 240) / p_dur
    s_w = sum(b["w"] * (b["end_s"] - b["start_s"]) for b in th_stock["timeline"] if b["start_s"] >= 240) / s_dur
    p_w = sum(b["w"] * (b["end_s"] - b["start_s"]) for b in th_patch["timeline"] if b["start_s"] >= 240) / p_dur
    s_mj = 1000.0 * s_w / s_mean
    p_mj = 1000.0 * p_w / p_mean

    ax_t.text(270, 50.5, f"{p_mean:.1f} doc/s\n{p_mj:.0f} mJ/doc", fontsize=7.3, color=C_PATCH,
              fontweight="bold", ha="center", va="bottom", linespacing=1.15)
    ax_t.text(270, 8.2, f"{s_mean:.1f} doc/s\n{s_mj:.0f} mJ/doc", fontsize=7.3, color=C_MUTED,
              ha="center", va="bottom", linespacing=1.15)
    ax_t.set_ylabel("Throughput (doc/s)")
    ax_t.set_xlabel("Elapsed load time (s)")
    ax_t.set_xlim(0, 305)
    ax_t.set_ylim(6, 63)

    fig.savefig(OUT_DIR / "edge-quant-thermal.png")
    plt.close(fig)


def main() -> None:
    configure_style()
    fig1_cross_platform()
    fig2_kernels_and_padding()
    fig3_edge_quant_thermal()
    for p in sorted(OUT_DIR.glob("*.png")):
        print(f"wrote {p.relative_to(REPO)} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
