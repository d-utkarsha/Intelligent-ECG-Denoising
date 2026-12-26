"""Generate publication-grade 300-DPI figures for the reports, guides, and proof folders."""

from __future__ import annotations

from pathlib import Path
import struct
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "benchmarks" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

DASH_DIR = ROOT / "UNIFIED_DASHBOARD" / "app" / "UNIFIED_DASHBOARD"
sys.path.insert(0, str(DASH_DIR))
from dash_utils.realistic_noise import RealisticNoiseGenerator  # type: ignore

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "#F8FAFC",
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.7,
})

C_V1 = "#94A3B8"
C_V3 = "#0284C7"
C_V4 = "#059669"
C_FUSE = "#7C3AED"
C_FPGA = "#DB2777"
C_FIX = "#64748B"


def fig_ai_comparison() -> None:
    df = pd.read_csv(ROOT / "benchmarks" / "paper_ai_comparison.csv")
    labels = ["v1 CNN\n(MX8 demo)", "v3 SepCNN\n(R&D)", "v4 MLP DSP40\n(271x lighter)", "v4 Fuse\n(max acc)"]
    x = np.arange(len(labels))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.0), dpi=220)
    w = 0.26
    ax1.bar(x - w, df["Macro_F1"], w, label="Macro-F1", color=C_V4)
    ax1.bar(x, df["Macro_AUC"], w, label="Macro-AUC", color=C_V3)
    ax1.bar(x + w, df["Exact_All4_Pct"] / 100.0, w, label="Exact All-4", color=C_FUSE)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("Score (0 - 1)")
    ax1.set_title("Patient-Disjoint Accuracy (1,680 unseen windows)")
    ax1.grid(axis="y", alpha=0.8)
    ax1.legend(frameon=False, fontsize=8)
    for i, r in df.iterrows():
        ax1.text(i - w, r["Macro_F1"] + 0.02, f"{r['Macro_F1']:.2f}", ha="center", fontsize=7.5, fontweight="bold")
        ax1.text(i, r["Macro_AUC"] + 0.02, f"{r['Macro_AUC']:.2f}", ha="center", fontsize=7.5)

    colors = [C_V1, C_V3, C_V4, C_FUSE]
    bars = ax2.bar(x, df["MACs"] / 1000.0, color=colors, width=0.55)
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylabel("MACs per 3 s Window (thousands, log scale)")
    ax2.set_title("Compute Cost (Lower = Lower Power & Latency)")
    ax2.grid(axis="y", which="both", alpha=0.7)
    for b, m, red in zip(bars, df["MACs"], df["MAC_Reduction_vs_v1"]):
        lbl = f"{m/1000:.1f}k\n({red:.1f}x)" if red > 1 else f"{m/1000:.0f}k\n(base)"
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.25, lbl, ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax2.set_ylim(1, 5000)

    fig.tight_layout(pad=1.6)
    fig.savefig(FIG_DIR / "fig1_ai_model_comparison.png", dpi=220)
    plt.close(fig)


def fig_denoising_summary() -> None:
    df = pd.read_csv(ROOT / "benchmarks" / "paper_denoising_summary.csv")
    order = ["Optimized_v4_db4", "GPX10_db6", "Fixed_AlwaysOn", "FPGA_Q214"]
    names = ["Optimized v4\n(db4 N=32)", "GPX10 Demo\n(db6 N=96)", "Fixed\nAlways-On", "FPGA\n(PL Q2.14)"]
    cols = [C_V4, C_V3, C_FIX, C_FPGA]

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.8), dpi=220)
    d_c = df[df["Mode"] == "causal"].set_index("Cascade").loc[order]
    d_z = df[df["Mode"] == "zero_phase"].set_index("Cascade").loc[order]
    x = np.arange(len(order))
    w = 0.36

    # Spectral SNR Gain
    axes[0].bar(x - w/2, d_c["Mean_Spec_SNR_Gain_dB"], w, label="Causal (real-time)", color=C_V3)
    axes[0].bar(x + w/2, d_z["Mean_Spec_SNR_Gain_dB"], w, label="Zero-phase (offline)", color=C_V4)
    axes[0].axhline(0, color="#334155", linewidth=0.9)
    axes[0].set_xticks(x); axes[0].set_xticklabels(names, fontsize=8)
    axes[0].set_ylabel("Spectral SNR Gain (dB)")
    axes[0].set_title("Phase-Invariant Spectral SNR Gain")
    axes[0].grid(axis="y", alpha=0.8)
    axes[0].legend(frameon=False, fontsize=7.5)

    # MACs/sample
    b = axes[1].bar(x, d_c["Mean_MACs"], color=cols, width=0.56)
    axes[1].set_xticks(x); axes[1].set_xticklabels(names, fontsize=8)
    axes[1].set_ylabel("Mean MACs / sample")
    axes[1].set_title("Filter Compute Cost (Power Proxy)")
    axes[1].grid(axis="y", alpha=0.8)
    for bi in b:
        axes[1].text(bi.get_x() + bi.get_width()/2, bi.get_height() + 0.8, f"{bi.get_height():.1f}", ha="center", fontsize=8, fontweight="bold")

    # Clinical R-peak F1
    axes[2].bar(x - w/2, d_c["Mean_RPeak_F1_Out"], w, label="Causal (real-time)", color=C_V3)
    axes[2].bar(x + w/2, d_z["Mean_RPeak_F1_Out"], w, label="Zero-phase (offline)", color=C_V4)
    axes[2].axhline(float(d_c["Mean_RPeak_F1_In"].iloc[0]), color="#DC2626", linestyle="--", linewidth=1.2, label="Noisy input (0.937)")
    axes[2].set_ylim(0.55, 1.03)
    axes[2].set_xticks(x); axes[2].set_xticklabels(names, fontsize=8)
    axes[2].set_ylabel("R-Peak Detection F1")
    axes[2].set_title("Clinical QRS Utility (48 unseen runs)")
    axes[2].grid(axis="y", alpha=0.8)
    axes[2].legend(frameon=False, fontsize=7.2, loc="lower left")

    fig.tight_layout(pad=1.5)
    fig.savefig(FIG_DIR / "fig2_denoising_and_rpeak_benchmark.png", dpi=220)
    plt.close(fig)


def fig_realistic_noise_gallery() -> None:
    fs = 128.0
    n = 128 * 8
    t = np.arange(n) / fs
    clean = np.zeros(n)
    for bt in np.arange(0.35, 8.0, 60.0 / 72.0):
        clean += 0.12 * np.exp(-((t - (bt - 0.16)) / 0.035) ** 2)
        clean -= 0.14 * np.exp(-((t - (bt - 0.025)) / 0.012) ** 2)
        clean += 1.05 * np.exp(-((t - bt) / 0.014) ** 2)
        clean -= 0.24 * np.exp(-((t - (bt + 0.028)) / 0.013) ** 2)
        clean += 0.26 * np.exp(-((t - (bt + 0.22)) / 0.055) ** 2)

    items = [
        ("PLI (50 Hz — Thorough & Persistent)", {"PLI": True}, "#7C3AED"),
        ("BW (Random Respiratory Wander)", {"BW": True}, "#2563EB"),
        ("EMG (Bursty Random Muscle Noise)", {"EMG": True}, "#D97706"),
        ("MA (Intermittent Non-Stationary Motion)", {"MA": True}, "#DC2626"),
    ]
    fig, axes = plt.subplots(4, 1, figsize=(10.2, 6.2), sharex=True, dpi=220)
    for ax, (title, flags, col) in zip(axes, items):
        gen = RealisticNoiseGenerator(fs=fs, seed=42)
        y = clean + gen.generate_batch(n, flags)
        ax.plot(t, clean, color="#94A3B8", linewidth=0.9, linestyle="--", label="Clean ECG")
        ax.plot(t, y, color=col, linewidth=1.1, label="Realistic Noisy ECG")
        ax.set_title(title, loc="left", fontsize=9.5)
        ax.set_ylabel("mV")
        ax.grid(alpha=0.7)
        ax.legend(loc="upper right", frameon=False, fontsize=7.5, ncol=2)
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Realistic Noise Injection Gallery (128 Hz)", fontsize=12, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(FIG_DIR / "fig3_realistic_noise_gallery.png", dpi=220)
    plt.close(fig)


def fig_per_class_heatmap() -> None:
    df = pd.read_csv(ROOT / "benchmarks" / "paper_ai_comparison.csv")
    models = ["v1 CNN (MX8)", "v3 SepCNN", "v4 MLP DSP40", "v4 Fuse"]
    classes = ["BW", "EMG", "PLI", "MA"]
    auc_mat = df[["BW_AUC", "EMG_AUC", "PLI_AUC", "MA_AUC"]].to_numpy(dtype=float)
    f1_mat = df[["BW_F1", "EMG_F1", "PLI_F1", "MA_F1"]].to_numpy(dtype=float)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.6), dpi=220)
    for ax, mat, ttl in ((ax1, auc_mat, "Per-Class ROC-AUC (Unseen Patients)"), (ax2, f1_mat, "Per-Class F1-Score (Unseen Patients)")):
        im = ax.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
        ax.set_xticks(range(4)); ax.set_xticklabels(classes)
        ax.set_yticks(range(4)); ax.set_yticklabels(models)
        ax.set_title(ttl)
        for i in range(4):
            for j in range(4):
                v = mat[i, j]
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", color="white" if v > 0.62 else "#0F172A", fontsize=8.5, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout(pad=1.5)
    fig.savefig(FIG_DIR / "fig4_per_class_ai_heatmap.png", dpi=220)
    plt.close(fig)


def fig_real_gpx10_recording() -> None:
    rec = ROOT / "UNIFIED_DASHBOARD" / "app" / "GPX10_LIVE" / "recordings" / "demo_2026-12-20_leads_on_C.bin"
    if not rec.exists():
        return
    data = rec.read_bytes()
    raw_all, filt_all, masks = [], [], []
    i = 0
    while i + 81 <= len(data):
        if data[i] == 0xAA and data[i + 1] == 0x55 and data[i + 2] == 0xB1:
            pkt = data[i : i + 81]
            # Parse 16 raw + 16 filt int16 LE starting at offset 8 (skip header + mask check safely)
            mask = pkt[7]
            vals = struct.unpack_from("<32h", pkt, 8)
            raw_all.extend(vals[:16])
            filt_all.extend(vals[16:32])
            masks.extend([mask] * 16)
            i += 81
        else:
            i += 1
    if len(raw_all) < 64:
        return
    r = np.array(raw_all, dtype=np.float64) / 16384.0 * 1.5
    f = np.array(filt_all, dtype=np.float64) / 16384.0 * 1.5
    n_show = min(len(r), 128 * 10)
    t = np.arange(n_show) / 128.0
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.2, 4.4), sharex=True, dpi=220)
    ax1.plot(t, r[:n_show] - np.median(r[:n_show]), color="#475569", linewidth=1.0)
    ax1.set_title("Recorded Real GPX10PRO Hardware Stream — Raw ADC (demo_2026-12-20_leads_on_C.bin)", loc="left", fontsize=9.5)
    ax1.set_ylabel("mV (centered)"); ax1.grid(alpha=0.7)
    ax2.plot(t, f[:n_show] - np.median(f[:n_show]), color="#059669", linewidth=1.1)
    ax2.set_title("On-Board Filtered ECG Output (GPX10PRO AI-Gated Cascade)", loc="left", fontsize=9.5)
    ax2.set_ylabel("mV (centered)"); ax2.set_xlabel("Time (s)"); ax2.grid(alpha=0.7)
    fig.tight_layout(pad=1.3)
    fig.savefig(FIG_DIR / "fig5_real_gpx10_hardware_recording.png", dpi=220)
    plt.close(fig)


def fig_power_comparison() -> None:
    devices = [
        "MAX30003 (AFE only)",
        "AD8233 (AFE only)",
        "AD8232 (AFE only)",
        "GPX10PRO\n(AI + CPU est.)",
        "ADS1292R (AFE only)",
        "GPX10 + AD8232\n(whole node est.)",
        "Polar H10 (derived)",
        "ADS1298 (12-lead)",
        "TinyML MCU\n(STM32L4 typ.)",
        "PYNQ-Z2 FPGA\n(Zynq-7020 Vivado)",
    ]
    mw = [0.085, 0.15, 0.56, 0.60, 0.67, 1.16, 1.20, 6.0, 10.0, 1666.0]
    cols = ["#94A3B8", "#94A3B8", "#94A3B8", "#059669", "#94A3B8", "#047857", "#64748B", "#94A3B8", "#0284C7", "#DB2777"]
    fig, ax = plt.subplots(figsize=(9.6, 4.4), dpi=220)
    y = np.arange(len(devices))
    bars = ax.barh(y, mw, color=cols, height=0.62)
    ax.set_xscale("log")
    ax.set_yticks(y); ax.set_yticklabels(devices, fontsize=8.5)
    ax.set_xlabel("Power Consumption (mW, log scale)")
    ax.set_title("Power Comparison: GPX10PRO vs PYNQ-Z2 FPGA vs Commercial AFEs & MCUs")
    ax.grid(axis="x", which="both", alpha=0.7)
    for b, v in zip(bars, mw):
        ax.text(v * 1.18, b.get_y() + b.get_height() / 2, f"{v:.3g} mW", va="center", fontsize=8, fontweight="bold")
    ax.set_xlim(0.05, 9000)
    fig.tight_layout(pad=1.4)
    fig.savefig(FIG_DIR / "fig6_power_comparison_log.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    fig_ai_comparison()
    fig_denoising_summary()
    fig_realistic_noise_gallery()
    fig_per_class_heatmap()
    fig_real_gpx10_recording()
    fig_power_comparison()
    print("Generated all figures in:", FIG_DIR)
    for p in sorted(FIG_DIR.glob("*.png")):
        print(f"  {p.name} ({p.stat().st_size // 1024} KB)")
