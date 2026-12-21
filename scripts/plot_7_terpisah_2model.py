"""
Membuat 7 grafik evaluasi TERPISAH untuk masing-masing metode (tidak dicampur dalam satu grafik),
dengan rentang sumbu yang disamakan agar mudah dibandingkan secara langsung:

  1. Model A — Duplicate (H2_D01_m11_dup_s2024)
     Output: results/analysis/grafik_7_terpisah/d01_duplicate/01..07.png
  2. Model B — Zero-Padding (H2_A00_m11_reference_s7)
     Output: results/analysis/grafik_7_terpisah/a00_zeropad/01..07.png

Salinan juga ditempatkan di web/static/charts/d01_duplicate/ dan web/static/charts/a00_zeropad/.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

BASE = Path(r"C:\Users\PENS\Documents\nia\skripshy")
RESULTS = BASE / "results"
OUT_ROOT = RESULTS / "analysis" / "grafik_7_terpisah"
WEB_CHARTS_ROOT = BASE / "web" / "static" / "charts"

MODELS = [
    {
        "slug": "d01_duplicate",
        "run_name": "H2_D01_m11_dup_s2024",
        "title": "Model A — M11 + Duplicate N<30 (D01_s2024)",
        "short": "D01 Duplicate",
        "cmap": "Blues",
        "accent": "#0284c7",
        "train_color": "#0284c7",
        "val_color": "#dc2626",
        "acc_val_color": "#16a34a",
    },
    {
        "slug": "a00_zeropad",
        "run_name": "H2_A00_m11_reference_s7",
        "title": "Model B — M11 Referensi + Zero-Pad N<30 (A00_s7)",
        "short": "A00 Zero-Pad",
        "cmap": "Purples",
        "accent": "#7c3aed",
        "train_color": "#7c3aed",
        "val_color": "#dc2626",
        "acc_val_color": "#16a34a",
    },
]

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


def load_run(run_name: str) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    rdir = RESULTS / run_name
    h = pd.read_csv(rdir / "history.csv")
    h["fold"] = h["fold"].astype(int)
    h["epoch"] = h["epoch"].astype(int)
    h["is_best"] = h["is_best"].astype(str).str.lower().isin(["true", "1", "yes"])
    pr = pd.read_csv(rdir / "predictions.csv")
    labels = pd.read_csv(rdir / "per_class.csv")["kelas"].astype(str).tolist()
    return h, pr, labels


# 1. Training Loss vs Validation Loss
def plot_01_loss(h: pd.DataFrame, spec: dict, out_dir: Path) -> Path:
    tr_col = "train_loss_raw" if "train_loss_raw" in h.columns else "train_loss"
    tr_lbl = "Train Loss (CE murni)" if tr_col == "train_loss_raw" else "Train Loss"

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2))
    axes_flat = axes.ravel()

    for f in range(5):
        ax = axes_flat[f]
        g = h[h["fold"] == f].sort_values("epoch")
        ax.plot(g["epoch"], g[tr_col], "--", lw=1.8, color=spec["train_color"], label=tr_lbl)
        ax.plot(g["epoch"], g["val_loss"], "-", lw=2.1, color=spec["val_color"], label="Val Loss (CE murni)")
        ax.set_title(f"{spec['short']} — Fold {f}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_ylim(0, 2.5)
        ax.grid(True, linestyle="--", alpha=0.35)
        if f == 0:
            ax.legend(loc="upper right")

    ax = axes_flat[5]
    agg = h.groupby("epoch").agg(
        tr_m=(tr_col, "mean"),
        tr_s=(tr_col, "std"),
        va_m=("val_loss", "mean"),
        va_s=("val_loss", "std"),
        n=("fold", "count"),
    ).reset_index()
    agg = agg[agg["n"] >= 3]
    ep = agg["epoch"].to_numpy()
    ax.plot(ep, agg["tr_m"], "--", lw=1.9, color=spec["train_color"], label=f"{tr_lbl} (mean)")
    ax.plot(ep, agg["va_m"], "-", lw=2.2, color=spec["val_color"], label="Val Loss (mean)")
    ax.fill_between(ep, np.maximum(0, agg["tr_m"] - agg["tr_s"].fillna(0)), agg["tr_m"] + agg["tr_s"].fillna(0), color=spec["train_color"], alpha=0.14)
    ax.fill_between(ep, np.maximum(0, agg["va_m"] - agg["va_s"].fillna(0)), agg["va_m"] + agg["va_s"].fillna(0), color=spec["val_color"], alpha=0.15)
    ax.set_title(f"Rata-rata 5 Fold (±SD) — {spec['short']}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_ylim(0, 2.5)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right")

    fig.suptitle(f"Grafik 1: Training Loss vs Validation Loss — {spec['title']}", fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    p = out_dir / "01_train_vs_val_loss.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return p


# 2. Training Accuracy vs Validation Accuracy
def plot_02_accuracy(h: pd.DataFrame, spec: dict, out_dir: Path) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2))
    axes_flat = axes.ravel()

    for f in range(5):
        ax = axes_flat[f]
        g = h[h["fold"] == f].sort_values("epoch")
        ax.plot(g["epoch"], g["train_acc"] * 100, "--", lw=1.8, color=spec["train_color"], label="Train Accuracy")
        ax.plot(g["epoch"], g["val_acc"] * 100, "-", lw=2.1, color=spec["acc_val_color"], label="Val Accuracy")
        ax.set_title(f"{spec['short']} — Fold {f}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(45, 102)
        ax.grid(True, linestyle="--", alpha=0.35)
        if f == 0:
            ax.legend(loc="lower right")

    ax = axes_flat[5]
    agg = h.groupby("epoch").agg(
        tr_m=("train_acc", "mean"),
        va_m=("val_acc", "mean"),
        n=("fold", "count"),
    ).reset_index()
    agg = agg[agg["n"] >= 3]
    ep = agg["epoch"].to_numpy()
    gap = float((agg["tr_m"].iloc[-1] - agg["va_m"].iloc[-1]) * 100)
    ax.plot(ep, agg["tr_m"] * 100, "--", lw=2.0, color=spec["train_color"], label="Train Acc (mean 5 fold)")
    ax.plot(ep, agg["va_m"] * 100, "-", lw=2.2, color=spec["acc_val_color"], label="Val Acc (mean 5 fold)")
    ax.fill_between(ep, agg["va_m"] * 100, agg["tr_m"] * 100, color="#f59e0b", alpha=0.18, label=f"Generalization gap (akhir: {gap:+.1f} pp)")
    ax.set_title(f"Rata-rata 5 Fold & Generalization Gap — {spec['short']}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(45, 102)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right")

    fig.suptitle(f"Grafik 2: Training Accuracy vs Validation Accuracy — {spec['title']}", fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    p = out_dir / "02_train_vs_val_accuracy.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return p


# 3. Validation Loss per Epoch + Min Val Loss, Best Epoch, Early Stopping
def plot_03_valloss(h: pd.DataFrame, spec: dict, out_dir: Path) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2))
    axes_flat = axes.ravel()
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for f in range(5):
        ax = axes_flat[f]
        g = h[h["fold"] == f].sort_values("epoch")
        ep = g["epoch"].to_numpy()
        vl = g["val_loss"].to_numpy()
        ax.plot(ep, vl, "-", lw=2.0, color=spec["accent"], label="Val loss")

        idx_min = int(np.argmin(vl))
        b_row = g[g["is_best"]].iloc[-1]
        stop_ep = int(ep[-1])

        ax.scatter([ep[idx_min]], [vl[idx_min]], s=65, color="#16a34a", zorder=5,
                   label=f"Min val loss (ep {ep[idx_min]}: {vl[idx_min]:.3f})")
        ax.scatter([b_row["epoch"]], [b_row["val_loss"]], marker="*", s=140, color="#f59e0b", edgecolor="black", lw=0.6, zorder=6,
                   label=f"Best val F1 (ep {int(b_row['epoch'])}: {b_row['val_loss']:.3f})")
        ax.axvline(stop_ep, color="#dc2626", linestyle=":", lw=1.6, label=f"Early stop (ep {stop_ep})")

        ax.set_title(f"{spec['short']} — Fold {f}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation Loss")
        ax.set_ylim(0, 1.1)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="upper right", fontsize=7.5)

    ax = axes_flat[5]
    for f in range(5):
        g = h[h["fold"] == f].sort_values("epoch")
        ax.plot(g["epoch"], g["val_loss"], lw=1.8, color=colors[f], label=f"Fold {f}")
    ax.set_title(f"Semua 5 Fold — {spec['short']}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Loss")
    ax.set_ylim(0, 1.1)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8)

    fig.suptitle(f"Grafik 3: Validation Loss per Epoch & Early Stopping — {spec['title']}", fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    p = out_dir / "03_val_loss_per_epoch.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return p


# 4. Confusion Matrix 29x29 Ternormalisasi (%)
def plot_04_cm(pr: pd.DataFrame, labels: list[str], spec: dict, out_dir: Path) -> Path:
    C = len(labels)
    cm = confusion_matrix(pr["y_true"], pr["y_pred"], labels=list(range(C)))
    pct = 100.0 * cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    acc = accuracy_score(pr["y_true"], pr["y_pred"]) * 100.0

    fig, ax = plt.subplots(figsize=(14.0, 12.0))
    im = ax.imshow(pct, cmap=spec["cmap"], vmin=0, vmax=100)
    ax.set_xticks(range(C))
    ax.set_yticks(range(C))
    ax.set_xticklabels(labels, rotation=90, fontsize=8.5)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("Kelas Prediksi", fontsize=10.5)
    ax.set_ylabel("Kelas Sebenarnya", fontsize=10.5)
    ax.set_title(f"Grafik 4: Confusion Matrix Ternormalisasi (%) — {spec['title']} (Acc {acc:.2f}%)", fontsize=12, fontweight="bold", pad=12)

    for i in range(C):
        for j in range(C):
            val = pct[i, j]
            if val >= 0.5:
                color = "white" if val >= 55 else ("#111827" if i == j else "#b91c1c")
                weight = "bold" if i == j else "normal"
                ax.text(j, i, f"{val:.1f}", ha="center", va="center", color=color, fontsize=6.8, fontweight=weight)

    cbar = fig.colorbar(im, ax=ax, fraction=0.036, pad=0.02)
    cbar.set_label("Persentase Recall / Konfusi (%)")
    fig.tight_layout()
    p = out_dir / "04_confusion_matrix.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return p


# 5. Precision, Recall, dan F1-Score per 29 Kelas
def plot_05_per_class(pr: pd.DataFrame, labels: list[str], spec: dict, out_dir: Path) -> Path:
    C = len(labels)
    p_arr, r_arr, f_arr, _ = precision_recall_fscore_support(
        pr["y_true"], pr["y_pred"], labels=list(range(C)), zero_division=0
    )
    df = pd.DataFrame(
        {
            "kelas": labels,
            "precision": p_arr * 100.0,
            "recall": r_arr * 100.0,
            "f1": f_arr * 100.0,
        }
    ).sort_values("f1", ascending=True).reset_index(drop=True)

    y = np.arange(C)
    bh = 0.27
    fig, ax = plt.subplots(figsize=(11.5, 11.0))
    ax.barh(y + bh, df["precision"], height=bh, color="#4c78a8", label=f"Precision (Macro {df['precision'].mean():.2f}%)")
    ax.barh(y, df["recall"], height=bh, color="#f58518", label=f"Recall (Macro {df['recall'].mean():.2f}%)")
    ax.barh(y - bh, df["f1"], height=bh, color="#54a24b", label=f"F1-Score (Macro {df['f1'].mean():.2f}%)")

    macro_f1 = float(df["f1"].mean())
    ax.axvline(macro_f1, color="#111827", linestyle="--", lw=1.3, label=f"Rata-rata Macro-F1 ({macro_f1:.2f}%)")

    for i, row in df.iterrows():
        ax.text(row["f1"] + 0.15, i - bh, f"{row['f1']:.1f}%", va="center", ha="left", fontsize=7.5, color="#166534", fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(df["kelas"], fontsize=9)
    ax.set_xlim(85, 102.5)
    ax.set_xlabel("Skor Metrik (%) — sumbu disamakan mulai 85% untuk kedua model")
    ax.set_title(f"Grafik 5: Precision, Recall, dan F1-Score per Kelas — {spec['title']}", fontsize=11.5, fontweight="bold")
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right")
    fig.tight_layout()
    p = out_dir / "05_precision_recall_f1_per_class.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return p


# 6. Learning Rate per Epoch (Skala Log) & Respons Val Loss
def plot_06_lr(h: pd.DataFrame, spec: dict, out_dir: Path) -> Path:
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.2))

    for f in range(5):
        g = h[h["fold"] == f].sort_values("epoch")
        ax1.step(g["epoch"], g["lr"], where="post", lw=2.0, color=colors[f], label=f"Fold {f}")
    ax1.set_yscale("log")
    ax1.set_ylim(4e-5, 1.5e-3)
    ax1.set_title(f"A. Jadwal Learning Rate per Fold — {spec['short']}")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Learning Rate (skala log)")
    ax1.grid(True, which="both", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower left")

    for f in [0, 2]:
        g = h[h["fold"] == f].sort_values("epoch")
        ep = g["epoch"].to_numpy()
        lrs = g["lr"].to_numpy()
        col = colors[f]
        ax2.plot(ep, g["val_loss"], "-", lw=2.0, color=col, label=f"Val loss Fold {f}")
        drops = [int(ep[i]) for i in range(1, len(lrs)) if lrs[i] < lrs[i - 1] * (1 - 1e-9)]
        for k, d_ep in enumerate(drops):
            ax2.axvline(
                d_ep,
                color=col,
                linestyle="--",
                alpha=0.55,
                lw=1.3,
                label=f"LR turun Fold {f} (ep {', '.join(map(str, drops))})" if k == 0 else None,
            )
    ax2.set_title(f"B. Respons Validation Loss saat LR Turun (Fold 0 & 2) — {spec['short']}")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation Loss")
    ax2.set_ylim(0, 1.05)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8)

    fig.suptitle(f"Grafik 6: Learning Rate per Epoch & Stabilitas Optimasi — {spec['title']}", fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    p = out_dir / "06_learning_rate_per_epoch.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return p


# 7. Perbandingan 5-Fold Cross Validation + Subset N<30 vs N>=30
def plot_07_5fold(h: pd.DataFrame, pr: pd.DataFrame, spec: dict, out_dir: Path) -> Path:
    C = int(max(pr["y_true"].max(), pr["y_pred"].max())) + 1
    rows = []
    for f in range(5):
        pf = pr[pr["fold"] == f]
        acc = accuracy_score(pf["y_true"], pf["y_pred"]) * 100.0
        mp, mr, mf1, _ = precision_recall_fscore_support(
            pf["y_true"], pf["y_pred"], labels=list(range(C)), average="macro", zero_division=0
        )
        hf = h[h["fold"] == f].sort_values("epoch")
        b_rows = hf[hf["is_best"]]
        b_vloss = float(b_rows["val_loss"].iloc[-1]) if len(b_rows) else float(hf["val_loss"].min())
        rows.append({"fold": f, "acc": acc, "prec": mp * 100, "rec": mr * 100, "f1": mf1 * 100, "vloss": b_vloss})
    df = pd.DataFrame(rows)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.2), gridspec_kw={"width_ratios": [1.8, 1.0, 0.9]})
    x = np.arange(5)
    w = 0.19
    metrik = [
        ("acc", "Accuracy", "#4c78a8"),
        ("prec", "Macro-Precision", "#f58518"),
        ("rec", "Macro-Recall", "#72b7b2"),
        ("f1", "Macro-F1", "#54a24b"),
    ]
    for k, (col, lbl, clr) in enumerate(metrik):
        bars = ax1.bar(x + (k - 1.5) * w, df[col], width=w, color=clr, label=lbl, alpha=0.92)
        if col == "f1":
            for b, val in zip(bars, df[col]):
                ax1.text(b.get_x() + b.get_width() / 2, val + 0.18, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    mean_acc = float(df["acc"].mean())
    ax1.axhline(mean_acc, color="#111827", linestyle="--", lw=1.2, label=f"Mean Acc ({mean_acc:.2f}% ± {df['acc'].std(ddof=1):.2f})")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Fold {f}" for f in range(5)])
    ax1.set_ylim(90, 101.5)
    ax1.set_ylabel("Skor (%)")
    ax1.set_title("A. Metrik Klasifikasi per Fold")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", ncol=2, fontsize=7.6)

    bars2 = ax2.bar(x, df["vloss"], width=0.52, color="#e45756", alpha=0.88)
    for b, val in zip(bars2, df["vloss"]):
        ax2.text(b.get_x() + b.get_width() / 2, val + 0.005, f"{val:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"Fold {f}" for f in range(5)])
    ax2.set_ylim(0, 0.28)
    ax2.set_ylabel("Validation Loss (best epoch)")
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
        ax3.text(b.get_x() + b.get_width() / 2, val + 0.18, f"{val:.2f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax3.set_xticks(np.arange(3))
    ax3.set_xticklabels(["Semua", "N<30", "N≥30"])
    ax3.set_ylim(90, 101.0)
    ax3.set_ylabel("Pooled Accuracy (%)")
    ax3.set_title("C. Panjang Video")
    ax3.grid(True, axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(f"Grafik 7: Konsistensi 5-Fold Cross Validation — {spec['title']}", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    p = out_dir / "07_perbandingan_5_fold.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return p


def main() -> None:
    for spec in MODELS:
        out_dir = OUT_ROOT / spec["slug"]
        web_dir = WEB_CHARTS_ROOT / spec["slug"]
        out_dir.mkdir(parents=True, exist_ok=True)
        web_dir.mkdir(parents=True, exist_ok=True)

        h, pr, labels = load_run(spec["run_name"])
        print(f"\n=== Membuat 7 grafik terpisah: {spec['title']} ===")
        paths = [
            plot_01_loss(h, spec, out_dir),
            plot_02_accuracy(h, spec, out_dir),
            plot_03_valloss(h, spec, out_dir),
            plot_04_cm(pr, labels, spec, out_dir),
            plot_05_per_class(pr, labels, spec, out_dir),
            plot_06_lr(h, spec, out_dir),
            plot_07_5fold(h, pr, spec, out_dir),
        ]
        for p in paths:
            shutil.copy2(p, web_dir / p.name)
            print(f"  OK: {spec['slug']}/{p.name} ({p.stat().st_size / 1024:.1f} KB)")

    print(f"\nSelesai! 14 grafik terpisah tersimpan di:\n  - {OUT_ROOT}\n  - {WEB_CHARTS_ROOT}")


if __name__ == "__main__":
    main()
