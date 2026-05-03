"""
report.py  --  visualizes pmu_probe JSON output

Usage:  python3 report.py pmu_report.json

Produces:
    pmu_visibility.png   -- which counters are accessible vs blocked
    m2_calibration.png   -- measured vs estimated simulation parameters
"""

import json
import sys
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

def load(path):
    with open(path) as f:
        return json.load(f)

def plot_visibility(data, out="pmu_visibility.png"):
    counters = data["pmu_accessibility"]["counters"]
    names    = [c["name"] for c in counters]
    access   = [c["accessible"] for c in counters]
    colors   = ["#16a34a" if a else "#dc2626" for a in access]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(names, [1]*len(names), color=colors, edgecolor="white")

    for i, c in enumerate(counters):
        label = "ACCESSIBLE" if c["accessible"] else \
                f"BLOCKED: {c.get('block_reason','permission denied')}"
        ax.text(0.02, i, label, va="center", fontsize=8,
                color="white", fontweight="bold")

    ax.set_xlim(0, 1)
    ax.set_xlabel("")
    ax.set_xticks([])
    ax.set_title(
        f"PMU Counter Accessibility — {data['system']['cpu_model']}\n"
        f"Bare Linux (left). Under seL4 VM without passthrough: ALL BLOCKED (right).",
        fontsize=10, pad=12)

    green = mpatches.Patch(color="#16a34a", label="Accessible (bare Linux)")
    red   = mpatches.Patch(color="#dc2626", label="Blocked (seL4 VM default)")
    ax.legend(handles=[green, red], loc="lower right")

    # Add a ghost "seL4 VM" column as annotation
    ax.axvline(x=0.5, color="gray", linestyle="--", alpha=0.4)
    ax.text(0.75, len(names)-0.5, "seL4 VM\n(all blocked)", ha="center",
            color="#dc2626", fontsize=9, alpha=0.7)

    plt.tight_layout()
    plt.savefig(out, dpi=150)
    print(f"Saved: {out}")

def plot_calibration(data, out="m2_calibration.png"):
    cal = data.get("methodology2_calibration", {})

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle(
        "Methodology 2 Simulation Parameter Calibration\n"
        "Estimated (physics model) vs Measured (PMU counters)",
        fontsize=11)

    # ── Plot 1: Cache warmup penalty ──
    ax = axes[0]
    warmup = cal.get("cache_warmup_penalty", {})
    if warmup:
        estimated = warmup.get("m2_estimate_pct", 15.0)
        measured  = warmup.get("measured_pct", 0.0)
        bars = ax.bar(["M2 Estimate\n(physics)", "Measured\n(PMU)"],
                      [estimated, measured],
                      color=["#3b82f6", "#16a34a"], width=0.5)
        ax.bar_label(bars, fmt="%.1f%%", padding=3)
        ax.set_title("cache_warmup_penalty_pct", fontsize=9)
        ax.set_ylabel("Overhead (%)")
        error = warmup.get("error_pct", 0)
        ax.set_xlabel(f"Estimation error: {error:.1f} pp", fontsize=8)
    else:
        ax.text(0.5, 0.5, "Counter blocked\n(no measurement)",
                ha="center", va="center", transform=ax.transAxes,
                color="#dc2626")
        ax.set_title("cache_warmup_penalty_pct", fontsize=9)

    # ── Plot 2: IPC / cpu_scale_factor ──
    ax = axes[1]
    ipc = cal.get("ipc_analysis", {})
    if ipc:
        x86_ipc  = ipc.get("measured_x86_ipc", 0)
        arm_ipc  = ipc.get("arm_a53_ipc_estimate", 1.2)
        ipc_comp = ipc.get("ipc_component_of_scale", 0)

        categories = ["x86 IPC\n(measured)", "ARM A53 IPC\n(estimated)",
                      "IPC scale\nfactor"]
        values     = [x86_ipc, arm_ipc, ipc_comp]
        colors_ipc = ["#3b82f6", "#f59e0b", "#8b5cf6"]
        bars = ax.bar(categories, values, color=colors_ipc, width=0.5)
        ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.set_title("cpu_scale_factor (IPC component)", fontsize=9)
        ax.set_ylabel("Instructions per cycle / ratio")
        ax.axhline(y=3.4, color="red", linestyle="--", alpha=0.5,
                   label="M2 range low (3.4)")
        ax.axhline(y=4.5, color="red", linestyle=":",  alpha=0.5,
                   label="M2 range high (4.5)")
        ax.legend(fontsize=7)
        ax.set_xlabel("Full scale = IPC ratio × SIMD width ratio",
                      fontsize=8)
    else:
        ax.text(0.5, 0.5, "Counter blocked\n(no measurement)",
                ha="center", va="center", transform=ax.transAxes,
                color="#dc2626")
        ax.set_title("cpu_scale_factor", fontsize=9)

    # ── Plot 3: Thermal drift ──
    ax = axes[2]
    thermal = cal.get("thermal_drift", {})
    samples = thermal.get("samples", [])
    if samples:
        xs = list(range(len(samples)))
        normalized = [s / samples[0] for s in samples]
        ax.plot(xs, normalized, "o-", color="#3b82f6",
                linewidth=2, markersize=6, label="Measured")
        ax.axhline(y=1.0, color="gray", linestyle="--",
                   alpha=0.5, label="Baseline")

        drift = thermal.get("first_to_last_drift_pct", 0)
        ax.set_title("thermal_drift_pct", fontsize=9)
        ax.set_xlabel(f"Run index  (drift: {drift:+.1f}%)", fontsize=8)
        ax.set_ylabel("Normalized cycle count")
        ax.legend(fontsize=8)
        ax.set_xticks(xs)

        # Shade M2 estimate range
        ax.axhspan(1.0, 1.06, alpha=0.1, color="orange",
                   label="M2 estimate range")
    else:
        ax.text(0.5, 0.5, "Counter blocked\n(no measurement)",
                ha="center", va="center", transform=ax.transAxes,
                color="#dc2626")
        ax.set_title("thermal_drift_pct", fontsize=9)

    plt.tight_layout()
    plt.savefig(out, dpi=150)
    print(f"Saved: {out}")

def print_summary(data):
    total     = data["pmu_accessibility"]["total_probed"]
    accessible= data["pmu_accessibility"]["accessible"]
    print("\n" + "="*55)
    print("  PMU PROBE SUMMARY")
    print("="*55)
    print(f"  Environment : {data['system']['execution_environment']}")
    print(f"  CPU         : {data['system']['cpu_model']}")
    print(f"  Kernel      : {data['system']['kernel']}")
    print(f"  Accessible  : {accessible}/{total} counters")
    print(f"  Blocked     : {total-accessible}/{total} counters")
    print()
    print("  Under seL4 VM (no passthrough): 0/10 expected")
    print("  Research task: patch VMM to restore visibility")
    print("="*55 + "\n")

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "pmu_report.json"
    data = load(path)
    print_summary(data)
    plot_visibility(data)
    plot_calibration(data)
    print("Done. Open pmu_visibility.png and m2_calibration.png")
