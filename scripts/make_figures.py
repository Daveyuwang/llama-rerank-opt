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
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results"
OUT_DIR = REPO / "docs" / "figures"

# At a 640 CSS-pixel display width, 10 points on a 6.4-inch canvas occupy about 14 pixels.
FIG_WIDTH = 6.4
C_STOCK = "#596B7C"   # slate gray
C_SRV = "#4A90D9"     # mid blue (0001-0002)
C_PATCH = "#164E87"   # deep cobalt (0001-0004 / patched)
C_GRAPH = "#0E7C7B"   # teal (0001-0006 graph cache)
C_PAD = "#BC520B"     # warm orange (optional 0007 padding / fail marker)
C_VLLM = "#6A4C93"    # muted plum (vLLM reference)
C_CPU = "#A06CD5"     # soft violet (CPU)
C_FAIL = "#C0392B"    # crimson (decisive flip / broken)
C_GRID = "#E5E7EB"
C_TEXT = "#1F2937"
C_MUTED = "#4B5563"


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 10,
        "text.color": C_TEXT,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "axes.labelcolor": C_TEXT,
        "xtick.color": C_TEXT,
        "ytick.color": C_TEXT,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.5,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 320,
    })


def load_json(rel: str) -> dict:
    return json.loads((RESULTS / rel).read_text(encoding="utf-8"))


def clean_axes(ax, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, color=C_GRID, linewidth=0.7, linestyle="-", zorder=0)
    ax.set_axisbelow(True)


def panel_heading(ax, title, columns):
    """Keep the legend in its own line between the heading and the data."""
    ax.set_title(title, loc="left", pad=28)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.005), ncol=columns, borderaxespad=0,
              handlelength=0.95, handletextpad=0.4, columnspacing=1.0)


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

    fig = plt.figure(figsize=(FIG_WIDTH, 6.6))
    top = fig.add_gridspec(1, 1, left=0.12, right=0.975, top=0.90, bottom=0.58)
    ax = fig.add_subplot(top[0])
    clean_axes(ax)

    # Each model group has its own stock reference. Server-only was measured on 0.6B.
    builds = [
        ("Stock", C_STOCK, "a_p95", [(-0.36, ab06_all), (1.02, ab4b_all)]),
        ("0001–0002", C_SRV, "b_p95", [(-0.12, ab06_srv)]),
        ("0001–0004", C_PATCH, "b_p95", [(0.12, ab06_all), (1.26, ab4b_all)]),
        ("vLLM bf16", C_VLLM, "b_p95", [(0.36, ab06_vllm), (1.50, ab4b_vllm)]),
    ]
    for build, color, metric, entries in builds:
        bars = ax.bar([x for x, _ in entries], [row[metric] for _, row in entries],
                      width=0.20, color=color, label=build)
        values = [f"{row[metric]:.0f}" for _, row in entries]
        if build != "Stock":
            values = [f"{value}\n({row['throughput_change']:+.0%})"
                      for value, (_, row) in zip(values, entries)]
        ax.bar_label(bars, labels=values, padding=3, linespacing=1.05)
    ax.set_xticks([0, 1.26], ["Qwen3-Reranker-0.6B", "Qwen3-Reranker-4B"])
    ax.set_ylabel("P95 latency (ms)")
    ax.set_ylim(0, 850)
    panel_heading(ax, "RTX 5080 CUDA · N=32", 4)

    # Horizontal groups leave room for paired values in the two narrower panels.
    lower = fig.add_gridspec(1, 2, left=0.115, right=0.975, bottom=0.085, top=0.415, wspace=0.39)
    ax = fig.add_subplot(lower[0])
    clean_axes(ax, "x")
    scopes = ["N32/metatool", "N32/apibank", "N32/all"]
    centers = np.arange(len(scopes))
    for offset, summary, model, color in [(-0.21, m5_06, "0.6B", C_SRV), (0.21, m5_4b, "4B", C_PATCH)]:
        gains = [summary[k]["throughput_change"] for k in scopes]
        bars = ax.barh(centers + offset, np.array(gains) * 100, height=0.34, color=color, label=model)
        ax.bar_label(bars, labels=[f"{gain:+.0%}\n({summary[k]['p95_change']:+.0%})"
                                   for gain, k in zip(gains, scopes)], padding=3, linespacing=1.0)
    ax.set_yticks(centers, ["MetaTool", "APIBank", "All"])
    ax.invert_yaxis()
    ax.set_xlim(0, 333)
    ax.set_xticks([0, 100, 200, 300])
    ax.set_xlabel("Throughput gain (%)")
    panel_heading(ax, "Apple M5 Metal · N=32", 2)

    ax = fig.add_subplot(lower[1])
    clean_axes(ax, "x")
    groups = ["0.6B\nrepeat", "0.6B\nonce", "4B\nrepeat"]
    centers = np.arange(len(groups))
    cache = [pad_06_nopad, cold_06_p6, pad_4b_nopad]
    padding = [pad_06_pad, cold_06_p7, pad_4b_pad]
    for offset, rows, metric, label, color in [
        (-0.26, cache, "a_p95", "Base", C_STOCK),
        (0.00, cache, "b_p95", "Cache", C_GRAPH),
        (0.26, padding, "b_p95", "Padded", C_PAD),
    ]:
        bars = ax.barh(centers + offset, [row[metric] for row in rows],
                       height=0.22, color=color, label=label)
        ax.bar_label(bars, fmt="%.1f", padding=3)
    ax.set_yticks(centers, groups)
    ax.invert_yaxis()
    ax.set_xlim(0, 40)
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.set_xlabel("P95 latency (ms)")
    panel_heading(ax, "RTX 5080 CUDA · N=1", 3)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "cross-platform-rerank.png")
    plt.close(fig)


def fig2_kernels_and_padding() -> None:
    """Two panels: Nsight Compute FA kernel time & SM balance; concurrent mixed-load P95 padding tradeoff."""
    ncu = load_json("profile/fa_ncu_main.json")
    mixed = load_json("graph-mixed-load/summary-0006-nocap.json")

    fig, axes = plt.subplots(2, 1, figsize=(FIG_WIDTH, 6.8))
    fig.subplots_adjust(left=0.125, right=0.98, top=0.90, bottom=0.10, hspace=0.85)
    ax = axes[0]
    clean_axes(ax)
    shapes = ["multiseq_prefix", "short_causal", "long_causal"]
    centers = np.arange(len(shapes))
    ax.axhline(100, color=C_STOCK, linewidth=0.9, linestyle="--")
    for offset, key, label, color in [
        (-0.29, "stock", "Stock", C_STOCK),
        (0.0, "0003", "0003 skip masked", C_SRV),
        (0.29, "all", "0003 + 0004 whole tiles", C_PATCH),
    ]:
        rows = [ncu[shape][key] for shape in shapes]
        relative = [100 * row["median_us"] / ncu[shape]["stock"]["median_us"]
                    for row, shape in zip(rows, shapes)]
        bars = ax.bar(centers + offset, relative, width=0.25, color=color, label=label)
        labels = [f"{row['median_us']:.0f}\n{row['sm_balance_pct']:.0f}%" for row in rows]
        ax.bar_label(bars, labels=labels, padding=3, linespacing=1.05)
    ax.set_xticks(centers, ["9 seqs with prefix\nKV 2304", "1 causal seq\nKV 2048", "1 causal seq\nKV 8192"])
    ax.set_ylim(0, 132)
    ax.set_yticks([0, 25, 50, 75, 100, 125])
    ax.set_ylabel("Kernel time (% of stock)")
    panel_heading(ax, "RTX 5080 · Flash attention main kernel", 3)
    ax.text(0.5, -0.26, "Bar labels show median time (μs) and SM balance (%).",
            transform=ax.transAxes, ha="center", va="top", color=C_MUTED)

    ax = axes[1]
    clean_axes(ax)
    points = [("30", "8"), ("30", "32"), ("40", "8"), ("40", "32")]
    centers = np.arange(len(points))
    for offset, key, label, color in [
        (-0.29, "A", "0001–0004", C_STOCK),
        (0.0, "B", "0001–0006 cache", C_GRAPH),
        (0.29, "C", "0001–0007 padded", C_PAD),
    ]:
        values = [mixed[rate]["pooled"][key][n]["p95_ms"] for rate, n in points]
        bars = ax.bar(centers + offset, values, width=0.25, color=color, label=label)
        ax.bar_label(bars, fmt="%.0f", padding=3)
    group_labels = []
    for rate, n in points:
        pooled = mixed[rate]["pooled"]
        change = pooled["C"][n]["p95_ms"] / pooled["B"][n]["p95_ms"] - 1
        group_labels.append(f"N={n} P95\n{rate} N=8 req/s\nPadding {change:+.0%}")
    ax.set_xticks(centers, group_labels)
    ax.set_ylabel("Pooled P95 latency (ms)")
    ax.set_ylim(0, 1350)
    ax.set_yticks([0, 300, 600, 900, 1200])
    panel_heading(ax, "Concurrent mixed load · 0.6B without a cache cap", 3)

    fig.savefig(OUT_DIR / "kernels-and-padding.png")
    plt.close(fig)


def fig3_edge_quant_thermal() -> None:
    """0.6B cross-platform quantization accuracy and the M5 sustained thermal run."""
    q_cuda = {
        "Q8_0 / F16 KV": load_json("quant/matrix/acc-patched-c1-c2.json")["results"]["N32/all"],
        "Q8_0 / q8_0 KV": load_json("quant/matrix/acc-patched-c1-c5.json")["results"]["N32/all"],
        "Q4_K_M (no imatrix)": load_json("edge/edge-ctl/acc-f16-q4kmctl8.json")["results"]["N32/all"],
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

    fig = plt.figure(figsize=(FIG_WIDTH, 8.25))
    top = fig.add_gridspec(1, 1, left=0.25, right=0.975, top=0.925, bottom=0.54)
    ax = fig.add_subplot(top[0])
    clean_axes(ax, "x")

    # Give the CPU result its own row so its value cannot obscure the Metal label.
    centers = []
    row = 0
    for idx, (config, cuda) in enumerate(q_cuda.items()):
        group = [(cuda, C_PATCH, "RTX 5080 CUDA")]
        if q_m5[config] is not None:
            group.append((q_m5[config], C_GRAPH, "M5 Metal"))
        if idx == 0:
            group.append((m5_cpu, C_CPU, "M5 CPU"))
        centers.append(row + (len(group) - 1) / 2)
        for result, color, backend in group:
            tau = result["kendall_tau_b"]
            bars = ax.barh(row, tau, height=0.87, color=color, label=backend if idx == 0 else None)
            flips = result["decisive_flips"]
            value = f"{tau:.3f}"
            if flips:
                value += f" ({flips} flip{'s' if flips > 1 else ''})"
            ax.bar_label(bars, labels=[value], padding=3, color=C_FAIL if flips else C_TEXT)
            if backend == "M5 Metal" and config in ("Q8_0 / F16 KV", "Q8_0 / q8_0 KV"):
                footprint = (f"{fp_q8:.1f} GiB" if config == "Q8_0 / F16 KV"
                             else f"{fp_q8kv:.1f} GiB ({fp_drop:.0f}%)")
                ax.text(0.022, row, f"M5 footprint  {footprint}", va="center", color="white")
            row += 1
        row += 0.6

    ax.set_yticks(centers, [label.replace(" (", "\n(") for label in q_cuda])
    ax.set_ylim(row - 1.05, -0.65)
    ax.set_xlim(0, 1.12)
    ax.set_xticks(np.arange(0, 1.1, 0.2))
    ax.set_xlabel(r"Rank correlation against F16 (Kendall $\tau_b$)")
    panel_heading(ax, "Quantization accuracy · 0.6B at N=32", 3)

    bottom = fig.add_gridspec(2, 1, left=0.125, right=0.97, top=0.392, bottom=0.105, hspace=0.16)
    power_ax = fig.add_subplot(bottom[0])
    throughput_ax = fig.add_subplot(bottom[1], sharex=power_ax)
    settled_start = 240
    for sub in (power_ax, throughput_ax):
        clean_axes(sub)
        sub.axvspan(settled_start, th_patch["load_seconds"], color="#EBEFF3", zorder=0)

    for data, label, color, style, marker, align, summary_x in [
        (th_stock, "Stock", C_STOCK, "--", "o", "right", 0.07),
        (th_patch, "Patched", C_PATCH, "-", "s", "left", 0.53),
    ]:
        bins = data["timeline"]
        midpoints = [(b["start_s"] + b["end_s"]) / 2 for b in bins]
        rates = [32 * b["requests"] / (b["end_s"] - b["start_s"]) for b in bins]
        power_ax.plot(midpoints, [b["w"] for b in bins], color=color, linestyle=style,
                      marker=marker, markersize=2.8, label=label)
        throughput_ax.plot(midpoints, rates, color=color, linestyle=style, marker=marker, markersize=2.8)

        heavy = next(b for b in bins if b["pressure"].get("Heavy"))
        start, end = heavy["start_s"], heavy["end_s"]
        for sub in (power_ax, throughput_ax):
            sub.axvspan(start, end, color=color, alpha=0.1, linewidth=0)
        power_ax.text((start + end) / 2, 20.6, f"{label} Heavy\n{start:.0f}–{end:.0f} s",
                      ha=align, va="top", color=color)

        settled = [b for b in bins if b["start_s"] >= settled_start]
        docs = sum(b["requests"] * 32 for b in settled)
        duration = settled[-1]["end_s"] - settled_start
        joules = sum(b["w"] * (b["end_s"] - b["start_s"]) for b in settled)
        fig.text(summary_x, 0.028, f"{label}   {docs / duration:.1f} doc/s · {1000 * joules / docs:.0f} mJ/doc",
                 color=color, weight="bold")
    power_ax.set_ylabel("SoC power (W)")
    power_ax.set_ylim(7, 21.5)
    power_ax.set_yticks([8, 12, 16, 20])
    power_ax.tick_params(axis="x", labelbottom=False)
    power_ax.text(270, 20.6, "Final minute", ha="center", va="top", color=C_MUTED)
    panel_heading(power_ax, "Apple M5 · 300 s fanless run · 0.6B Q8_0", 2)
    throughput_ax.set_ylabel("Docs/s")
    throughput_ax.set_xticks(range(0, 301, 50))
    throughput_ax.set_xlim(0, 301)
    throughput_ax.set_ylim(12, 62)
    throughput_ax.set_yticks([20, 30, 40, 50, 60])
    throughput_ax.set_xlabel("Elapsed load time (s)")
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
