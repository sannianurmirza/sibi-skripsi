r"""
Membuat 7 grafik evaluasi TERPISAH (300 DPI) + Grafik 8 (Stabilitas 5-Seed & Benchmark)
untuk kategori SIBI apa pun (alphabet 26 kelas / number 41 kelas / affix 18 kelas).

Output:
  results_<cat>/analysis/grafik_7_terpisah/d01_duplicate/01..07.png
  results_<cat>/analysis/grafik_7_terpisah/a00_zeropad/01..07.png
  results_<cat>/analysis/grafik_7_terpisah/08_perbandingan_5_seed_<cat>.png

Contoh perintah:
  .\.venv\Scripts\python.exe scripts/plot_7_category_terpisah.py --category alphabet
  .\.venv\Scripts\python.exe scripts/plot_7_category_terpisah.py --category number
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

BASE = Path(r"C:\Users\PENS\Documents\nia\skripshy")

CAT_META = {
    "alphabet": {"title": "Alphabet", "unit": "Huruf", "ho_2025": 93.94},
    "number": {"title": "Number", "unit": "Angka", "ho_2025": 91.48},
    "affix": {"title": "Affix", "unit": "Imbuhan", "ho_2025": 68.17},
}

plt.rcParams.update(
    {
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def pilih_run_terbaik(results_dir: Path, analysis_dir: Path, cat: str, prefix: str, fallback: str) -> str:
    agg_p = analysis_dir / f"agregasi_5seed_{cat}.json"
    key = "dup" if "dup" in prefix else "pad"
    if agg_p.exists():
        agg = json.loads(agg_p.read_text(encoding="utf-8"))
        m = agg.get("methods", {}).get(key)
        if m and (results_dir / m["best_run_name"] / "history.csv").exists():
            return str(m["best_run_name"])
    best_name, best_f1 = fallback, -1.0
    for d in sorted(results_dir.glob(f"{prefix}_s*")):
        sp, hp = d / "summary.json", d / "history.csv"
        if sp.exists() and hp.exists():
            f1 = float(json.loads(sp.read_text(encoding="utf-8"))["semua"]["pooled"]["macro_f1"])
            if f1 > best_f1:
                best_f1 = f1
                best_name = d.name
    return best_name


def load_run(results_dir: Path, run_name: str) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    rdir = results_dir / run_name
    h = pd.read_csv(rdir / "history.csv")
    h["fold"] = h["fold"].astype(int)
    h["epoch"] = h["epoch"].astype(int)
    h["is_best"] = h["is_best"].astype(str).str.lower().isin(["true", "1", "yes"])
    pr = pd.read_csv(rdir / "predictions.csv")
    labels = pd.read_csv(rdir / "per_class.csv")["kelas"].astype(str).tolist()
    return h, pr, labels


def plot_01_loss(h: pd.DataFrame, spec: dict, out_dir: Path, ylim_max: float) -> Path:
    tr_col = "train_loss_raw" if "train_loss_raw" in h.columns else "train_loss"
    tr_lbl = "Train Loss (CE murni)" if tr_col == "train_loss_raw" else "Train Loss"
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2))
    af = axes.ravel()
    for f in range(5):
        ax = af[f]
        g = h[h["fold"] == f].sort_values("epoch")
        ax.plot(g["epoch"], g[tr_col], "--", lw=1.8, color=spec["train_color"], label=tr_lbl)
        ax.plot(g["epoch"], g["val_loss"], "-", lw=2.1, color=spec["val_color"], label="Val Loss (CE murni)")
        ax.set_title(f"{spec['short']} — Fold {f}")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.set_ylim(0, ylim_max)
        ax.grid(True, linestyle="--", alpha=0.35)
        if f == 0: ax.legend(loc="upper right")
    ax = af[5]
    agg = h.groupby("epoch").agg(tr_m=(tr_col, "mean"), tr_s=(tr_col, "std"), va_m=("val_loss", "mean"), va_s=("val_loss", "std"), n=("fold", "count")).reset_index()
    agg = agg[agg["n"] >= 3]
    ep = agg["epoch"].to_numpy()
    ax.plot(ep, agg["tr_m"], "--", lw=1.9, color=spec["train_color"], label=f"{tr_lbl} (mean)")
    ax.plot(ep, agg["va_m"], "-", lw=2.2, color=spec["val_color"], label="Val Loss (mean)")
    ax.fill_between(ep, np.maximum(0, agg["tr_m"] - agg["tr_s"].fillna(0)), agg["tr_m"] + agg["tr_s"].fillna(0), color=spec["train_color"], alpha=0.14)
    ax.fill_between(ep, np.maximum(0, agg["va_m"] - agg["va_s"].fillna(0)), agg["va_m"] + agg["va_s"].fillna(0), color=spec["val_color"], alpha=0.15)
    ax.set_title(f"Rata-rata 5 Fold (±SD) — {spec['short']}")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.set_ylim(0, ylim_max)
    ax.grid(True, linestyle="--", alpha=0.35); ax.legend(loc="upper right")
    fig.suptitle(f"Grafik 1: Training Loss vs Validation Loss — {spec['title']}", fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    p = out_dir / "01_train_vs_val_loss.png"
    fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    return p


def plot_02_accuracy(h: pd.DataFrame, spec: dict, out_dir: Path) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2))
    af = axes.ravel()
    for f in range(5):
        ax = af[f]
        g = h[h["fold"] == f].sort_values("epoch")
        ax.plot(g["epoch"], g["train_acc"] * 100, "--", lw=1.8, color=spec["train_color"], label="Train Accuracy")
        ax.plot(g["epoch"], g["val_acc"] * 100, "-", lw=2.1, color=spec["acc_val_color"], label="Val Accuracy")
        ax.set_title(f"{spec['short']} — Fold {f}")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy (%)"); ax.set_ylim(30, 102)
        ax.grid(True, linestyle="--", alpha=0.35)
        if f == 0: ax.legend(loc="lower right")
    ax = af[5]
    agg = h.groupby("epoch").agg(tr_m=("train_acc", "mean"), va_m=("val_acc", "mean"), n=("fold", "count")).reset_index()
    agg = agg[agg["n"] >= 3]
    ep = agg["epoch"].to_numpy()
    gap = float((agg["tr_m"].iloc[-1] - agg["va_m"].iloc[-1]) * 100)
    ax.plot(ep, agg["tr_m"] * 100, "--", lw=2.0, color=spec["train_color"], label="Train Acc (mean 5 fold)")
    ax.plot(ep, agg["va_m"] * 100, "-", lw=2.2, color=spec["acc_val_color"], label="Val Acc (mean 5 fold)")
    ax.fill_between(ep, agg["va_m"] * 100, agg["tr_m"] * 100, color="#f59e0b", alpha=0.18, label=f"Generalization gap (akhir: {gap:+.1f} pp)")
    ax.set_title(f"Rata-rata 5 Fold & Generalization Gap — {spec['short']}")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy (%)"); ax.set_ylim(30, 102)
    ax.grid(True, linestyle="--", alpha=0.35); ax.legend(loc="lower right")
    fig.suptitle(f"Grafik 2: Training Accuracy vs Validation Accuracy — {spec['title']}", fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    p = out_dir / "02_train_vs_val_accuracy.png"
    fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    return p


def plot_03_valloss(h: pd.DataFrame, spec: dict, out_dir: Path, vl_ylim: float) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2))
    af = axes.ravel()
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for f in range(5):
        ax = af[f]
        g = h[h["fold"] == f].sort_values("epoch")
        ep, vl = g["epoch"].to_numpy(), g["val_loss"].to_numpy()
        ax.plot(ep, vl, "-", lw=2.0, color=spec["accent"], label="Val loss")
        idx_min = int(np.argmin(vl))
        b_row = g[g["is_best"]].iloc[-1]
        stop_ep = int(ep[-1])
        ax.scatter([ep[idx_min]], [vl[idx_min]], s=65, color="#16a34a", zorder=5, label=f"Min val loss (ep {ep[idx_min]}: {vl[idx_min]:.3f})")
        ax.scatter([b_row["epoch"]], [b_row["val_loss"]], marker="*", s=140, color="#f59e0b", edgecolor="black", lw=0.6, zorder=6, label=f"Best val F1 (ep {int(b_row['epoch'])}: {b_row['val_loss']:.3f})")
        ax.axvline(stop_ep, color="#dc2626", linestyle=":", lw=1.6, label=f"Early stop (ep {stop_ep})")
        ax.set_title(f"{spec['short']} — Fold {f}")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Validation Loss"); ax.set_ylim(0, vl_ylim)
        ax.grid(True, linestyle="--", alpha=0.35); ax.legend(loc="upper right", fontsize=7.4)
    ax = af[5]
    for f in range(5):
        g = h[h["fold"] == f].sort_values("epoch")
        ax.plot(g["epoch"], g["val_loss"], lw=1.8, color=colors[f], label=f"Fold {f}")
    ax.set_title(f"Semua 5 Fold — {spec['short']}")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Validation Loss"); ax.set_ylim(0, vl_ylim)
    ax.grid(True, linestyle="--", alpha=0.35); ax.legend(loc="upper right", fontsize=8)
    fig.suptitle(f"Grafik 3: Validation Loss per Epoch & Early Stopping — {spec['title']}", fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    p = out_dir / "03_val_loss_per_epoch.png"
    fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    return p


def plot_04_cm(pr: pd.DataFrame, labels: list[str], spec: dict, out_dir: Path, unit: str) -> Path:
    C = len(labels)
    cm = confusion_matrix(pr["y_true"], pr["y_pred"], labels=list(range(C)))
    pct = 100.0 * cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    acc = accuracy_score(pr["y_true"], pr["y_pred"]) * 100.0

    side = 12.5 if C <= 26 else 16.5
    tick_fs = 8.8 if C <= 26 else 7.2
    cell_fs = 7.0 if C <= 26 else 5.4
    fig, ax = plt.subplots(figsize=(side + 1.2, side))
    im = ax.imshow(pct, cmap=spec["cmap"], vmin=0, vmax=100)
    ax.set_xticks(range(C)); ax.set_yticks(range(C))
    ax.set_xticklabels(labels, rotation=90 if C > 20 else 45, ha="center" if C > 20 else "right", fontsize=tick_fs)
    ax.set_yticklabels(labels, fontsize=tick_fs)
    ax.set_xlabel(f"Kelas Prediksi ({unit})", fontsize=10.5)
    ax.set_ylabel(f"Kelas Sebenarnya ({unit})", fontsize=10.5)
    ax.set_title(f"Grafik 4: Confusion Matrix {C}×{C} Ternormalisasi (%) — {spec['title']} (Acc {acc:.2f}%)", fontsize=11.8, fontweight="bold", pad=12)

    for i in range(C):
        for j in range(C):
            val = pct[i, j]
            if val >= 0.8:
                color = "white" if val >= 55 else ("#111827" if i == j else "#b91c1c")
                ax.text(j, i, f"{val:.0f}" if C > 30 else f"{val:.1f}", ha="center", va="center", color=color, fontsize=cell_fs, fontweight="bold" if i == j else "normal")

    cbar = fig.colorbar(im, ax=ax, fraction=0.036, pad=0.02)
    cbar.set_label("Persentase Recall / Konfusi (%)")
    fig.tight_layout()
    p = out_dir / "04_confusion_matrix.png"
    fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    return p


def plot_05_per_class(pr: pd.DataFrame, labels: list[str], spec: dict, out_dir: Path, xlim_min: float) -> Path:
    C = len(labels)
    p_arr, r_arr, f_arr, _ = precision_recall_fscore_support(pr["y_true"], pr["y_pred"], labels=list(range(C)), zero_division=0)
    df = pd.DataFrame({"kelas": labels, "precision": p_arr * 100.0, "recall": r_arr * 100.0, "f1": f_arr * 100.0}).sort_values("f1", ascending=True).reset_index(drop=True)

    y = np.arange(C)
    bh = 0.27
    fig_h = max(8.6, C * 0.36)
    fig, ax = plt.subplots(figsize=(11.5, fig_h))
    ax.barh(y + bh, df["precision"], height=bh, color="#4c78a8", label=f"Precision (Macro {df['precision'].mean():.2f}%)")
    ax.barh(y, df["recall"], height=bh, color="#f58518", label=f"Recall (Macro {df['recall'].mean():.2f}%)")
    ax.barh(y - bh, df["f1"], height=bh, color="#54a24b", label=f"F1-Score (Macro {df['f1'].mean():.2f}%)")
    macro_f1 = float(df["f1"].mean())
    ax.axvline(macro_f1, color="#111827", linestyle="--", lw=1.3, label=f"Rata-rata Macro-F1 ({macro_f1:.2f}%)")
    for i, row in df.iterrows():
        ax.text(row["f1"] + 0.25, i - bh, f"{row['f1']:.1f}%", va="center", ha="left", fontsize=7.4, color="#166534", fontweight="bold")
    ax.set_yticks(y); ax.set_yticklabels(df["kelas"], fontsize=8.8)
    ax.set_xlim(xlim_min, 103.5)
    ax.set_xlabel(f"Skor Metrik (%) — sumbu disamakan mulai {xlim_min:.0f}% untuk kedua model")
    ax.set_title(f"Grafik 5: Precision, Recall, dan F1-Score per {C} Kelas — {spec['title']}", fontsize=11.2, fontweight="bold")
    ax.grid(True, axis="x", linestyle="--", alpha=0.35); ax.legend(loc="lower right")
    fig.tight_layout()
    p = out_dir / "05_precision_recall_f1_per_class.png"
    fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    return p


def plot_06_lr(h: pd.DataFrame, spec: dict, out_dir: Path, vl_ylim: float) -> Path:
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.2))
    for f in range(5):
        g = h[h["fold"] == f].sort_values("epoch")
        ax1.step(g["epoch"], g["lr"], where="post", lw=2.0, color=colors[f], label=f"Fold {f}")
    ax1.set_yscale("log"); ax1.set_ylim(4e-5, 1.5e-3)
    ax1.set_title(f"A. Jadwal Learning Rate per Fold — {spec['short']}")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Learning Rate (skala log)")
    ax1.grid(True, which="both", linestyle="--", alpha=0.35); ax1.legend(loc="lower left")
    for f in [0, 2]:
        g = h[h["fold"] == f].sort_values("epoch")
        ep, lrs, col = g["epoch"].to_numpy(), g["lr"].to_numpy(), colors[f]
        ax2.plot(ep, g["val_loss"], "-", lw=2.0, color=col, label=f"Val loss Fold {f}")
        drops = [int(ep[i]) for i in range(1, len(lrs)) if lrs[i] < lrs[i - 1] * (1 - 1e-9)]
        for k, d_ep in enumerate(drops):
            ax2.axvline(d_ep, color=col, linestyle="--", alpha=0.55, lw=1.3, label=f"LR turun Fold {f} (ep {', '.join(map(str, drops))})" if k == 0 else None)
    ax2.set_title(f"B. Respons Validation Loss saat LR Turun (Fold 0 & 2) — {spec['short']}")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Validation Loss"); ax2.set_ylim(0, vl_ylim)
    ax2.grid(True, linestyle="--", alpha=0.35); ax2.legend(loc="upper right", fontsize=8)
    fig.suptitle(f"Grafik 6: Learning Rate per Epoch & Stabilitas Optimasi — {spec['title']}", fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    p = out_dir / "06_learning_rate_per_epoch.png"
    fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    return p


def plot_07_5fold(h: pd.DataFrame, pr: pd.DataFrame, spec: dict, out_dir: Path, acc_ymin: float, vl_bar_max: float) -> Path:
    C = int(max(pr["y_true"].max(), pr["y_pred"].max())) + 1
    rows = []
    for f in range(5):
        pf = pr[pr["fold"] == f]
        acc = accuracy_score(pf["y_true"], pf["y_pred"]) * 100.0
        mp, mr, mf1, _ = precision_recall_fscore_support(pf["y_true"], pf["y_pred"], labels=list(range(C)), average="macro", zero_division=0)
        hf = h[h["fold"] == f].sort_values("epoch")
        br = hf[hf["is_best"]]
        b_vloss = float(br["val_loss"].iloc[-1]) if len(br) else float(hf["val_loss"].min())
        rows.append({"fold": f, "acc": acc, "prec": mp * 100, "rec": mr * 100, "f1": mf1 * 100, "vloss": b_vloss})
    df = pd.DataFrame(rows)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.2), gridspec_kw={"width_ratios": [1.8, 1.0, 0.9]})
    x, w = np.arange(5), 0.19
    for k, (col, lbl, clr) in enumerate([("acc", "Accuracy", "#4c78a8"), ("prec", "Macro-Precision", "#f58518"), ("rec", "Macro-Recall", "#72b7b2"), ("f1", "Macro-F1", "#54a24b")]):
        bars = ax1.bar(x + (k - 1.5) * w, df[col], width=w, color=clr, label=lbl, alpha=0.92)
        if col == "f1":
            for b, val in zip(bars, df[col]):
                ax1.text(b.get_x() + b.get_width() / 2, val + 0.25, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    mean_acc = float(df["acc"].mean())
    ax1.axhline(mean_acc, color="#111827", linestyle="--", lw=1.2, label=f"Mean Acc ({mean_acc:.2f}% ± {df['acc'].std(ddof=1):.2f})")
    ax1.set_xticks(x); ax1.set_xticklabels([f"Fold {f}" for f in range(5)])
    ax1.set_ylim(acc_ymin, 101.5); ax1.set_ylabel("Skor (%)"); ax1.set_title("A. Metrik Klasifikasi per Fold")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35); ax1.legend(loc="lower right", ncol=2, fontsize=7.6)

    bars2 = ax2.bar(x, df["vloss"], width=0.52, color="#e45756", alpha=0.88)
    for b, val in zip(bars2, df["vloss"]):
        ax2.text(b.get_x() + b.get_width() / 2, val + 0.008, f"{val:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax2.set_xticks(x); ax2.set_xticklabels([f"Fold {f}" for f in range(5)])
    ax2.set_ylim(0, vl_bar_max); ax2.set_ylabel("Validation Loss (best epoch)")
    ax2.set_title(f"B. Val Loss Terbaik (Mean {df['vloss'].mean():.3f})")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)

    m_short = pr["n_frames"] < 30
    sub_vals = [
        accuracy_score(pr["y_true"], pr["y_pred"]) * 100.0,
        accuracy_score(pr.loc[m_short, "y_true"], pr.loc[m_short, "y_pred"]) * 100.0,
        accuracy_score(pr.loc[~m_short, "y_true"], pr.loc[~m_short, "y_pred"]) * 100.0,
    ]
    bars3 = ax3.bar(np.arange(3), sub_vals, width=0.55, color=spec["accent"], alpha=0.9)
    for b, val in zip(bars3, sub_vals):
        ax3.text(b.get_x() + b.get_width() / 2, val + 0.25, f"{val:.2f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax3.set_xticks(np.arange(3)); ax3.set_xticklabels(["Semua", "N<30", "N≥30"])
    ax3.set_ylim(acc_ymin, 101.5); ax3.set_ylabel("Pooled Accuracy (%)"); ax3.set_title("C. Panjang Video")
    ax3.grid(True, axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(f"Grafik 7: Konsistensi 5-Fold Cross Validation — {spec['title']}", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    p = out_dir / "07_perbandingan_5_fold.png"
    fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    return p


def plot_08_5seed(cat: str, analysis_dir: Path, out_root: Path) -> Path | None:
    csv_p = analysis_dir / f"ringkasan_5seed_{cat}.csv"
    if not csv_p.exists():
        return None
    df = pd.read_csv(csv_p)
    if df["seed"].nunique() < 2:
        return None

    cm = CAT_META[cat]
    seeds = sorted(df["seed"].unique().tolist())
    x, w = np.arange(len(seeds)), 0.34
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), gridspec_kw={"width_ratios": [1.5, 1.0]})

    ymin_a = max(60.0, np.floor(min(df["pooled_acc"].min(), cm["ho_2025"]) - 4.0))
    for k, (m, lbl, col) in enumerate([("dup", "M11 Duplicate (N<30)", "#0284c7"), ("pad", "M11 Zero-Pad (N<30)", "#7c3aed")]):
        sub = df[df["method"] == m].set_index("seed")
        vals = [float(sub.loc[s, "pooled_acc"]) if s in sub.index else np.nan for s in seeds]
        bars = ax1.bar(x + (k - 0.5) * w, vals, width=w, color=col, alpha=0.9, label=f"{lbl} (Mean {np.nanmean(vals):.2f}% ± {np.nanstd(vals, ddof=1):.2f})")
        for b, v in zip(bars, vals):
            if not np.isnan(v):
                ax1.text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax1.axhline(cm["ho_2025"], color="#dc2626", linestyle=":", lw=1.5, label=f"Ho & Santoso (2025) — {cm['ho_2025']:.2f}%")
    ax1.set_xticks(x); ax1.set_xticklabels([f"Seed {s}" for s in seeds])
    ax1.set_ylim(ymin_a, 101.5); ax1.set_ylabel("Pooled Accuracy (%)")
    ax1.set_title(f"A. Stabilitas Lintas 5 Seed ({cm['title']})")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35); ax1.legend(loc="lower right", fontsize=8)

    cats = ["Semua", "N<30", "N≥30"]
    cols_c = ["pooled_acc", "short_pooled_acc", "long_pooled_acc"]
    xc = np.arange(len(cats))
    ymin_b = max(60.0, np.floor(df[cols_c].min().min() - 5.0))
    for k, (m, lbl, col) in enumerate([("dup", "M11 Duplicate", "#0284c7"), ("pad", "M11 Zero-Pad", "#7c3aed")]):
        sub = df[df["method"] == m]
        means = [float(sub[c].mean()) for c in cols_c]
        sds = [float(sub[c].std(ddof=1)) if len(sub) > 1 else 0.0 for c in cols_c]
        bars = ax2.bar(xc + (k - 0.5) * w, means, yerr=sds, capsize=4, width=w, color=col, alpha=0.9, label=lbl)
        for b, v, sd in zip(bars, means, sds):
            ax2.text(b.get_x() + b.get_width() / 2, v + sd + 0.3, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax2.set_xticks(xc); ax2.set_xticklabels(cats)
    ax2.set_ylim(ymin_b, 101.5); ax2.set_ylabel("Mean Pooled Accuracy ± SD (%)")
    ax2.set_title("B. Rata-rata 5-Seed per Panjang Video")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35); ax2.legend(loc="lower right", fontsize=8.2)

    fig.suptitle(f"Grafik 8: Validasi 5-Seed {cm['title']} — M11 Duplicate vs Zero-Pad vs Benchmark", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    p = out_root / f"08_perbandingan_5_seed_{cat}.png"
    fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    return p


def main() -> None:
    ap = argparse.ArgumentParser(description="Buat 7 grafik evaluasi terpisah (+ Grafik 8 5-seed) untuk kategori SIBI.")
    ap.add_argument("--category", required=True, choices=["alphabet", "number", "affix"])
    ap.add_argument("--dup-run", default=None)
    ap.add_argument("--pad-run", default=None)
    args = ap.parse_args()

    cat = args.category
    cm = CAT_META[cat]
    results_dir = BASE / f"results_{cat}"
    analysis_dir = results_dir / "analysis"
    out_root = analysis_dir / "grafik_7_terpisah"

    dup_run = args.dup_run or pilih_run_terbaik(results_dir, analysis_dir, cat, f"D01_{cat}_m11_dup", f"D01_{cat}_m11_dup_s2024")
    pad_run = args.pad_run or pilih_run_terbaik(results_dir, analysis_dir, cat, f"A00_{cat}_m11_pad", f"A00_{cat}_m11_pad_s2024")

    models = [
        {
            "slug": "d01_duplicate",
            "run_name": dup_run,
            "title": f"Model A — {cm['title']} M11 + Duplicate N<30 ({dup_run.split('_')[-1]})",
            "short": f"{cm['title']} D01 Duplicate",
            "cmap": "Blues", "accent": "#0284c7", "train_color": "#0284c7", "val_color": "#dc2626", "acc_val_color": "#16a34a",
        },
        {
            "slug": "a00_zeropad",
            "run_name": pad_run,
            "title": f"Model B — {cm['title']} M11 + Zero-Pad N<30 ({pad_run.split('_')[-1]})",
            "short": f"{cm['title']} A00 Zero-Pad",
            "cmap": "Purples", "accent": "#7c3aed", "train_color": "#7c3aed", "val_color": "#dc2626", "acc_val_color": "#16a34a",
        },
    ]

    loaded = {}
    max_loss, max_vl, min_cls, min_fold, max_bvl = 2.5, 1.2, 80.0, 85.0, 0.35
    for spec in models:
        h, pr, labels = load_run(results_dir, spec["run_name"])
        loaded[spec["slug"]] = (h, pr, labels)
        tr_col = "train_loss_raw" if "train_loss_raw" in h.columns else "train_loss"
        max_loss = max(max_loss, float(max(h[tr_col].max(), h["val_loss"].max())) * 1.08)
        max_vl = max(max_vl, float(h["val_loss"].max()) * 1.08)
        p_arr, r_arr, f_arr, _ = precision_recall_fscore_support(pr["y_true"], pr["y_pred"], labels=list(range(len(labels))), zero_division=0)
        min_cls = min(min_cls, float(min(p_arr.min(), r_arr.min(), f_arr.min())) * 100.0)
        for f in range(5):
            pf = pr[pr["fold"] == f]
            min_fold = min(min_fold, accuracy_score(pf["y_true"], pf["y_pred"]) * 100.0)
            hf = h[h["fold"] == f]
            br = hf[hf["is_best"]]
            bvl = float(br["val_loss"].iloc[-1]) if len(br) else float(hf["val_loss"].min())
            max_bvl = max(max_bvl, bvl * 1.25)

    ylim_loss = round(min(max_loss, 3.5), 1)
    vl_ylim = round(min(max_vl, 2.2), 1)
    xlim_min = max(0.0, np.floor((min_cls - 4.0) / 5.0) * 5.0)
    acc_ymin = max(50.0, np.floor((min_fold - 5.0) / 5.0) * 5.0)
    vl_bar_max = round(max_bvl, 2)

    out_root.mkdir(parents=True, exist_ok=True)
    for spec in models:
        out_dir = out_root / spec["slug"]
        out_dir.mkdir(parents=True, exist_ok=True)
        h, pr, labels = loaded[spec["slug"]]
        print(f"\n=== Membuat 7 grafik terpisah: {spec['title']} ({spec['run_name']}) ===")
        for p in [
            plot_01_loss(h, spec, out_dir, ylim_loss),
            plot_02_accuracy(h, spec, out_dir),
            plot_03_valloss(h, spec, out_dir, vl_ylim),
            plot_04_cm(pr, labels, spec, out_dir, cm["unit"]),
            plot_05_per_class(pr, labels, spec, out_dir, xlim_min),
            plot_06_lr(h, spec, out_dir, vl_ylim),
            plot_07_5fold(h, pr, spec, out_dir, acc_ymin, vl_bar_max),
        ]:
            print(f"  OK: {spec['slug']}/{p.name} ({p.stat().st_size / 1024:.1f} KB)")

    p8 = plot_08_5seed(cat, analysis_dir, out_root)
    if p8 is not None:
        print(f"\n  OK: {p8.name} ({p8.stat().st_size / 1024:.1f} KB)")
    print(f"\nSelesai! Grafik tersimpan di: {out_root}")


if __name__ == "__main__":
    main()
