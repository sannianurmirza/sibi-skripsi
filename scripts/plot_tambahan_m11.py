"""
Membuat 2 grafik pelengkap keseluruhan untuk model utama A00_m11_reference (M11):
  - 08_akurasi_per_signer.png            : Akurasi per 22 signer (±SD 5 seed) + % video N<30
  - 09_perbandingan_ablasi_dan_ketahanan.png : Perbandingan M11 vs baseline, ablasi, N<30, dan refold/LOSO

Disimpan di results/analysis/grafik_7/ (300 dpi).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(r"C:\Users\PENS\Documents\nia\skripshy")
ANALYSIS = BASE / "results" / "analysis"
OUT_DIR = ANALYSIS / "grafik_7"

plt.rcParams.update(
    {
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.5,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def buat_grafik_signer() -> Path:
    df = pd.read_csv(ANALYSIS / "per_signer_A00_m11_reference.csv").sort_values("akurasi", ascending=True).reset_index(drop=True)
    y = np.arange(len(df))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 8.2), sharey=True, gridspec_kw={"width_ratios": [2.2, 1.0]})

    colors = ["#d62728" if a < 92 else ("#f58518" if a < 95 else "#4c78a8") for a in df["akurasi"]]
    ax1.barh(y, df["akurasi"], xerr=df["sd_antar_run"], capsize=2.5, color=colors, alpha=0.9)
    mean_acc = float(df["akurasi"].mean())
    ax1.axvline(mean_acc, color="#222222", linestyle="--", lw=1.3, label=f"Rata-rata 22 Signer ({mean_acc:.2f}%)")
    for i, r in df.iterrows():
        ax1.text(r["akurasi"] + r["sd_antar_run"] + 0.25, i, f"{r['akurasi']:.1f}%", va="center", ha="left", fontsize=7.8, fontweight="bold")
    ax1.set_yticks(y)
    ax1.set_yticklabels([f"Signer {int(s)} (F{int(f)})" for s, f in zip(df["signer"], df["fold"])], fontsize=8.8)
    ax1.set_xlim(80, 103.5)
    ax1.set_xlabel("Akurasi (%) ± SD antar 5 seed")
    ax1.set_title("A. Akurasi per Signer (diurutkan dari terendah)")
    ax1.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right")

    ax2.barh(y, df["persen_N<30"], color="#72b7b2", alpha=0.88)
    for i, r in df.iterrows():
        ax2.text(r["persen_N<30"] + 0.8, i, f"{r['persen_N<30']:.1f}%", va="center", ha="left", fontsize=7.8)
    ax2.set_xlim(0, 78)
    ax2.set_xlabel("Proporsi Video Pendek N<30 (%)")
    ax2.set_title("B. Proporsi Video Pendek per Signer")
    ax2.grid(True, axis="x", linestyle="--", alpha=0.35)

    fig.suptitle("Grafik 8: Performa per 22 Signer & Hubungannya dengan Proporsi Video Pendek (M11 / A00)", fontsize=12, y=1.01)
    fig.tight_layout()
    p = OUT_DIR / "08_akurasi_per_signer.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return p


def buat_grafik_ablasi() -> Path:
    tu = pd.read_csv(ANALYSIS / "tabel_utama.csv").set_index("grup")
    urutan = [
        ("01_main_model_lengkap", "Baseline 01 (Raw Lips, 1 seed)", "Baseline"),
        ("B01_hands_meanpool", "Baseline Tangan + MeanPool (3 seed)", "Baseline"),
        ("02_tanpa_bibir", "Baseline 02 Tanpa Bibir (1 seed)", "Baseline"),
        ("03_hanya_tangan", "Baseline 03 Hanya Tangan (1 seed)", "Baseline"),
        ("A04_m11_no_velocity", "Ablasi A04: Tanpa Velocity (5 seed)", "Ablasi"),
        ("A03_m11_no_hand_local", "Ablasi A03 / M06: Tanpa Hand-Local (5 seed)", "Ablasi"),
        ("A01_m11_no_lips", "Ablasi A01: Tanpa Bibir (5 seed)", "Ablasi"),
        ("A06_m11_no_modality_dropout", "Ablasi A06: Tanpa Modality Drop (5 seed)", "Ablasi"),
        ("A02_m11_no_attention", "Ablasi A02: Tanpa Attention (5 seed)", "Ablasi"),
        ("A05_m11_concat_no_gate", "Ablasi A05: Concat Tanpa Gate (5 seed)", "Ablasi"),
        ("D02_m11_interp", "M11 + N<30 Interpolasi (3 seed)", "Video Pendek"),
        ("D01_m11_dup", "M11 + N<30 Duplikasi (3 seed)", "Video Pendek"),
        ("A00_m11_reference@refold7", "Ketahanan: M11 @Refold7 (3 seed)", "Ketahanan"),
        ("A00_m11_reference@loso", "Ketahanan: M11 @LOSO 22-Fold (1 seed)", "Ketahanan"),
        ("A00_m11_reference", "MODEL UTAMA: M11 / A00 (5 seed)", "Utama"),
    ]
    warna_kat = {
        "Baseline": "#b07aa1",
        "Ablasi": "#4c78a8",
        "Video Pendek": "#72b7b2",
        "Ketahanan": "#f58518",
        "Utama": "#2ca02c",
    }

    rows = []
    for key, label, kat in urutan:
        if key in tu.index:
            r = tu.loc[key]
            rows.append(
                {
                    "label": label,
                    "kat": kat,
                    "acc": float(r["semua_acc"]),
                    "sd_seed": 0.0 if pd.isna(r["semua_acc_sd_seed"]) else float(r["semua_acc_sd_seed"]),
                }
            )
    df = pd.DataFrame(rows)
    y = np.arange(len(df))

    fig, ax = plt.subplots(figsize=(12.2, 7.6))
    colors = [warna_kat[k] for k in df["kat"]]
    ax.barh(y, df["acc"], xerr=df["sd_seed"], capsize=3, color=colors, alpha=0.92)
    ref_acc = float(df[df["kat"] == "Utama"]["acc"].iloc[0])
    ax.axvline(ref_acc, color="#2ca02c", linestyle="--", lw=1.3, alpha=0.8)

    for i, r in df.iterrows():
        sd_txt = f" ±{r['sd_seed']:.2f}" if r["sd_seed"] > 0 else ""
        fw = "bold" if r["kat"] == "Utama" else "normal"
        ax.text(r["acc"] + r["sd_seed"] + 0.18, i, f"{r['acc']:.2f}%{sd_txt}", va="center", ha="left", fontsize=8.3, fontweight=fw)

    ax.set_yticks(y)
    ax.set_yticklabels(df["label"], fontsize=8.8)
    ax.set_xlim(82, 100.5)
    ax.set_xlabel("Akurasi Rata-rata (%) — error bar = ±SD antar seed (jika >1 seed)")
    ax.set_title("Grafik 9: Perbandingan Keseluruhan Model Utama M11 (A00) vs Baseline, Ablasi, N<30, dan Ketahanan", fontsize=11.5)
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)

    handles = [plt.Rectangle((0, 0), 1, 1, color=c, label=k) for k, c in warna_kat.items()]
    ax.legend(handles=handles, loc="lower right", title="Kategori")
    fig.tight_layout()
    p = OUT_DIR / "09_perbandingan_ablasi_dan_ketahanan.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return p


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p8 = buat_grafik_signer()
    p9 = buat_grafik_ablasi()
    print(f"Tersimpan:\n  - {p8}\n  - {p9}")


if __name__ == "__main__":
    main()
