"""
Membuat paket 7 grafik evaluasi perbandingan berdampingan antara 2 model terbaik SIBI:
  - Model A: D01_m11_dup_s2024    (M11 + Duplicate N<30)
  - Model B: A00_m11_reference_s7 (M11 Referensi + Zero-Pad N<30)

Output (PNG 300 dpi):
  - results/analysis/grafik_7_perbandingan/01_train_vs_val_loss.png .. 07_perbandingan_5_fold.png
  - Salinan otomatis ke web/static/charts/ agar tampil langsung di aplikasi web.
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
OUT_DIR = RESULTS / "analysis" / "grafik_7_perbandingan"
WEB_CHARTS_DIR = BASE / "web" / "static" / "charts"

RUN_A = "H2_D01_m11_dup_s2024"
RUN_B = "H2_A00_m11_reference_s7"
NAME_A = "Model A: D01 Duplicate (s2024)"
NAME_B = "Model B: A00 Zero-Pad (s7)"
SHORT_A = "D01 Dup"
SHORT_B = "A00 Pad"

COL_A = "#0284c7"  # Biru cerah
COL_B = "#7c3aed"  # Ungu
COL_A_LIGHT = "#38bdf8"
COL_B_LIGHT = "#a78bfa"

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


# ----------------------------------------------------------------------------
# Grafik 1: Training Loss vs Validation Loss
# ----------------------------------------------------------------------------
def buat_grafik_1(hA: pd.DataFrame, hB: pd.DataFrame, out_dir: Path) -> Path:
    tr_col = "train_loss_raw" if "train_loss_raw" in hA.columns and "train_loss_raw" in hB.columns else "train_loss"
    fig, axes = plt.subplots(2, 3, figsize=(16.0, 8.4))
    axes_flat = axes.ravel()

    for f in range(5):
        ax = axes_flat[f]
        gA = hA[hA["fold"] == f].sort_values("epoch")
        gB = hB[hB["fold"] == f].sort_values("epoch")
        ax.plot(gA["epoch"], gA[tr_col], "--", lw=1.5, color=COL_A, alpha=0.7, label=f"{SHORT_A} Train")
        ax.plot(gA["epoch"], gA["val_loss"], "-", lw=2.1, color=COL_A, label=f"{SHORT_A} Val")
        ax.plot(gB["epoch"], gB[tr_col], "--", lw=1.5, color=COL_B, alpha=0.7, label=f"{SHORT_B} Train")
        ax.plot(gB["epoch"], gB["val_loss"], "-", lw=2.1, color=COL_B, label=f"{SHORT_B} Val")
        ax.set_title(f"Fold {f} — Train vs Val Loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Cross-Entropy Loss (murni)")
        ymax = max(float(gA[tr_col].max()), float(gB[tr_col].max()), 1.5)
        ax.set_ylim(0, min(2.6, ymax * 1.05))
        ax.grid(True, linestyle="--", alpha=0.35)
        if f == 0:
            ax.legend(loc="upper right", ncol=2, fontsize=7.5)

    # Panel 6: Rata-rata 5 Fold
    ax = axes_flat[5]
    for h, col, lbl in [(hA, COL_A, SHORT_A), (hB, COL_B, SHORT_B)]:
        agg = h.groupby("epoch").agg(tr=(tr_col, "mean"), va=("val_loss", "mean"), n=("fold", "count")).reset_index()
        agg = agg[agg["n"] >= 3]
        ax.plot(agg["epoch"], agg["tr"], "--", lw=1.7, color=col, alpha=0.7, label=f"{lbl} Train (mean)")
        ax.plot(agg["epoch"], agg["va"], "-", lw=2.3, color=col, label=f"{lbl} Val (mean)")
    ax.set_title("Perbandingan Rata-rata 5 Fold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss (murni)")
    ax.set_ylim(0, 2.2)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8)

    fig.suptitle(f"Grafik 1: Training Loss vs Validation Loss — {NAME_A} vs {NAME_B}", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    p = out_dir / "01_train_vs_val_loss.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return p


# ----------------------------------------------------------------------------
# Grafik 2: Training Accuracy vs Validation Accuracy
# ----------------------------------------------------------------------------
def buat_grafik_2(hA: pd.DataFrame, hB: pd.DataFrame, out_dir: Path) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(16.0, 8.4))
    axes_flat = axes.ravel()

    for f in range(5):
        ax = axes_flat[f]
        gA = hA[hA["fold"] == f].sort_values("epoch")
        gB = hB[hB["fold"] == f].sort_values("epoch")
        ax.plot(gA["epoch"], gA["train_acc"] * 100, "--", lw=1.5, color=COL_A, alpha=0.7, label=f"{SHORT_A} Train")
        ax.plot(gA["epoch"], gA["val_acc"] * 100, "-", lw=2.1, color=COL_A, label=f"{SHORT_A} Val")
        ax.plot(gB["epoch"], gB["train_acc"] * 100, "--", lw=1.5, color=COL_B, alpha=0.7, label=f"{SHORT_B} Train")
        ax.plot(gB["epoch"], gB["val_acc"] * 100, "-", lw=2.1, color=COL_B, label=f"{SHORT_B} Val")
        ax.set_title(f"Fold {f} — Train vs Val Accuracy")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(45, 102)
        ax.grid(True, linestyle="--", alpha=0.35)
        if f == 0:
            ax.legend(loc="lower right", ncol=2, fontsize=7.5)

    ax = axes_flat[5]
    for h, col, lbl in [(hA, COL_A, SHORT_A), (hB, COL_B, SHORT_B)]:
        agg = h.groupby("epoch").agg(tr=("train_acc", "mean"), va=("val_acc", "mean"), n=("fold", "count")).reset_index()
        agg = agg[agg["n"] >= 3]
        gap = float((agg["tr"].iloc[-1] - agg["va"].iloc[-1]) * 100)
        ax.plot(agg["epoch"], agg["tr"] * 100, "--", lw=1.7, color=col, alpha=0.7, label=f"{lbl} Train")
        ax.plot(agg["epoch"], agg["va"] * 100, "-", lw=2.3, color=col, label=f"{lbl} Val (gap {gap:+.1f} pp)")
    ax.set_title("Rata-rata 5 Fold & Generalization Gap")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(45, 102)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8)

    fig.suptitle(f"Grafik 2: Training Accuracy vs Validation Accuracy — {NAME_A} vs {NAME_B}", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    p = out_dir / "02_train_vs_val_accuracy.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return p


# ----------------------------------------------------------------------------
# Grafik 3: Validation Loss per Epoch + Best Epoch & Early Stopping
# ----------------------------------------------------------------------------
def buat_grafik_3(hA: pd.DataFrame, hB: pd.DataFrame, out_dir: Path) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(16.0, 8.4))
    axes_flat = axes.ravel()
    best_eps_A, stop_eps_A, best_eps_B, stop_eps_B = [], [], [], []

    for f in range(5):
        ax = axes_flat[f]
        for h, col, lbl, b_list, s_list in [
            (hA, COL_A, SHORT_A, best_eps_A, stop_eps_A),
            (hB, COL_B, SHORT_B, best_eps_B, stop_eps_B),
        ]:
            g = h[h["fold"] == f].sort_values("epoch")
            ep = g["epoch"].to_numpy()
            vl = g["val_loss"].to_numpy()
            b_row = g[g["is_best"]].iloc[-1]
            b_ep = int(b_row["epoch"])
            s_ep = int(ep[-1])
            b_list.append(b_ep)
            s_list.append(s_ep)

            ax.plot(ep, vl, "-", lw=2.0, color=col, label=f"{lbl} (best ep {b_ep}: {b_row['val_loss']:.3f})")
            ax.scatter([b_ep], [b_row["val_loss"]], marker="*", s=130, color=col, edgecolor="black", lw=0.6, zorder=6)
            ax.axvline(s_ep, color=col, linestyle=":", lw=1.4, alpha=0.75)

        ax.set_title(f"Fold {f} — Val Loss, ★ Best & Early Stop")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation Loss")
        ax.set_ylim(0, 1.1)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="upper right", fontsize=7.6)

    # Panel 6: Perbandingan Best Epoch & Early Stop per Fold
    ax = axes_flat[5]
    x = np.arange(5)
    w = 0.34
    ax.bar(x - w / 2, stop_eps_A, width=w, color=COL_A_LIGHT, alpha=0.45, edgecolor=COL_A, label=f"{SHORT_A} Early Stop")
    ax.bar(x - w / 2, best_eps_A, width=w, color=COL_A, label=f"{SHORT_A} Best Epoch (avg {np.mean(best_eps_A):.1f})")
    ax.bar(x + w / 2, stop_eps_B, width=w, color=COL_B_LIGHT, alpha=0.45, edgecolor=COL_B, label=f"{SHORT_B} Early Stop")
    ax.bar(x + w / 2, best_eps_B, width=w, color=COL_B, label=f"{SHORT_B} Best Epoch (avg {np.mean(best_eps_B):.1f})")
    for i in range(5):
        ax.text(i - w / 2, best_eps_A[i] + 0.8, str(best_eps_A[i]), ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=COL_A)
        ax.text(i + w / 2, best_eps_B[i] + 0.8, str(best_eps_B[i]), ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=COL_B)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Fold {f}" for f in range(5)])
    ax.set_ylabel("Epoch")
    ax.set_title("Perbandingan Best Epoch vs Early Stop")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=7.2)

    fig.suptitle(f"Grafik 3: Validation Loss per Epoch & Early Stopping — {NAME_A} vs {NAME_B}", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    p = out_dir / "03_val_loss_per_epoch.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return p


# ----------------------------------------------------------------------------
# Grafik 4: Confusion Matrix 29x29 Berdampingan
# ----------------------------------------------------------------------------
def buat_grafik_4(prA: pd.DataFrame, prB: pd.DataFrame, labels: list[str], out_dir: Path) -> Path:
    C = len(labels)
    fig, axes = plt.subplots(1, 2, figsize=(23.5, 10.8))

    for ax, pr, title, cmap in [
        (axes[0], prA, f"{NAME_A}\nAcc {accuracy_score(prA['y_true'], prA['y_pred'])*100:.2f}%", "Blues"),
        (axes[1], prB, f"{NAME_B}\nAcc {accuracy_score(prB['y_true'], prB['y_pred'])*100:.2f}%", "Purples"),
    ]:
        cm = confusion_matrix(pr["y_true"], pr["y_pred"], labels=list(range(C)))
        pct = 100.0 * cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        im = ax.imshow(pct, cmap=cmap, vmin=0, vmax=100)
        ax.set_xticks(range(C))
        ax.set_yticks(range(C))
        ax.set_xticklabels(labels, rotation=90, fontsize=7.8)
        ax.set_yticklabels(labels, fontsize=7.8)
        ax.set_xlabel("Kelas Prediksi", fontsize=10)
        ax.set_ylabel("Kelas Sebenarnya", fontsize=10)
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
        for i in range(C):
            for j in range(C):
                val = pct[i, j]
                if val >= 0.5:
                    color = "white" if val >= 55 else ("#111827" if i == j else "#b91c1c")
                    weight = "bold" if i == j else "normal"
                    ax.text(j, i, f"{val:.1f}", ha="center", va="center", color=color, fontsize=6.0, fontweight=weight)
        fig.colorbar(im, ax=ax, fraction=0.036, pad=0.02, label="Recall / Konfusi (%)")

    fig.suptitle("Grafik 4: Perbandingan Confusion Matrix Ternormalisasi per Baris (%) — 29 Kelas SIBI", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    p = out_dir / "04_confusion_matrix.png"
    fig.savefig(p, dpi=250, bbox_inches="tight")
    plt.close(fig)
    return p


# ----------------------------------------------------------------------------
# Grafik 5: Precision, Recall, dan F1-Score per 29 Kelas (Perbandingan)
# ----------------------------------------------------------------------------
def buat_grafik_5(prA: pd.DataFrame, prB: pd.DataFrame, labels: list[str], out_dir: Path) -> Path:
    C = len(labels)
    pA, rA, fA, _ = precision_recall_fscore_support(prA["y_true"], prA["y_pred"], labels=list(range(C)), zero_division=0)
    pB, rB, fB, _ = precision_recall_fscore_support(prB["y_true"], prB["y_pred"], labels=list(range(C)), zero_division=0)

    df = pd.DataFrame(
        {
            "kelas": labels,
            "pA": pA * 100,
            "rA": rA * 100,
            "fA": fA * 100,
            "pB": pB * 100,
            "rB": rB * 100,
            "fB": fB * 100,
        }
    )
    df["mean_f1"] = (df["fA"] + df["fB"]) / 2.0
    df["delta_f1"] = df["fA"] - df["fB"]
    df = df.sort_values("mean_f1", ascending=True).reset_index(drop=True)

    y = np.arange(C)
    h = 0.38
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 11.2), gridspec_kw={"width_ratios": [1.8, 1.0]}, sharey=True)

    # Panel A: F1-Score D01 vs A00
    ax1.barh(y + h / 2, df["fA"], height=h, color=COL_A, label=f"{SHORT_A} F1 (Macro {df['fA'].mean():.2f}%)")
    ax1.barh(y - h / 2, df["fB"], height=h, color=COL_B, label=f"{SHORT_B} F1 (Macro {df['fB'].mean():.2f}%)")
    ax1.axvline(df["fA"].mean(), color=COL_A, linestyle="--", lw=1.2)
    ax1.axvline(df["fB"].mean(), color=COL_B, linestyle=":", lw=1.2)
    for i, row in df.iterrows():
        ax1.text(row["fA"] + 0.12, i + h / 2, f"{row['fA']:.1f}", va="center", ha="left", fontsize=7.0, color=COL_A, fontweight="bold")
        ax1.text(row["fB"] + 0.12, i - h / 2, f"{row['fB']:.1f}", va="center", ha="left", fontsize=7.0, color=COL_B)
    ax1.set_yticks(y)
    ax1.set_yticklabels(df["kelas"], fontsize=9)
    ax1.set_xlim(88, 102.0)
    ax1.set_xlabel("F1-Score (%)")
    ax1.set_title("A. Perbandingan F1-Score per Kelas (29 Kata SIBI)")
    ax1.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right")

    # Panel B: Selisih ΔF1 (D01 - A00) + ringkasan Precision/Recall
    bar_cols = [COL_A if v > 0.05 else (COL_B if v < -0.05 else "#94a3b8") for v in df["delta_f1"]]
    ax2.barh(y, df["delta_f1"], height=0.62, color=bar_cols, alpha=0.9)
    ax2.axvline(0, color="#111827", lw=1.0)
    for i, v in enumerate(df["delta_f1"]):
        ha = "left" if v >= 0 else "right"
        off = 0.12 if v >= 0 else -0.12
        ax2.text(v + off, i, f"{v:+.1f}", va="center", ha=ha, fontsize=7.2, fontweight="bold")
    lim = max(4.5, float(df["delta_f1"].abs().max()) + 1.2)
    ax2.set_xlim(-lim, lim)
    ax2.set_xlabel(f"Selisih ΔF1 = {SHORT_A} − {SHORT_B} (poin %)")
    ax2.set_title(f"B. Keunggulan per Kelas\n(Biru: {SHORT_A} unggul | Ungu: {SHORT_B} unggul)")
    ax2.grid(True, axis="x", linestyle="--", alpha=0.35)

    summary_txt = (
        f"Macro Precision: {SHORT_A} {df['pA'].mean():.2f}% vs {SHORT_B} {df['pB'].mean():.2f}%  |  "
        f"Macro Recall: {SHORT_A} {df['rA'].mean():.2f}% vs {SHORT_B} {df['rB'].mean():.2f}%  |  "
        f"Macro F1: {SHORT_A} {df['fA'].mean():.2f}% vs {SHORT_B} {df['fB'].mean():.2f}%"
    )
    fig.suptitle(f"Grafik 5: Precision, Recall, dan F1-Score per Kelas\n{summary_txt}", fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    p = out_dir / "05_precision_recall_f1_per_class.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return p


# ----------------------------------------------------------------------------
# Grafik 6: Learning Rate per Epoch (Skala Log) & Respons Val Loss
# ----------------------------------------------------------------------------
def buat_grafik_6(hA: pd.DataFrame, hB: pd.DataFrame, out_dir: Path) -> Path:
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.2))

    for row_idx, (h, title) in enumerate([(hA, NAME_A), (hB, NAME_B)]):
        ax1, ax2 = axes[row_idx]
        # Kiri: LR step plot 5 fold
        for f in range(5):
            g = h[h["fold"] == f].sort_values("epoch")
            ax1.step(g["epoch"], g["lr"], where="post", lw=2.0, color=colors[f], label=f"Fold {f}")
        ax1.set_yscale("log")
        ax1.set_title(f"{title} — Jadwal Learning Rate (5 Fold)")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Learning Rate (skala log)")
        ax1.grid(True, which="both", linestyle="--", alpha=0.35)
        ax1.legend(loc="lower left", ncol=2, fontsize=8)

        # Kanan: Respons Val Loss saat LR turun (Fold 0 & Fold 2)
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
        ax2.set_title(f"{title} — Respons Val Loss saat LR Turun (Fold 0 & 2)")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Validation Loss")
        ax2.set_ylim(0, 1.05)
        ax2.grid(True, linestyle="--", alpha=0.35)
        ax2.legend(loc="upper right", fontsize=7.8)

    fig.suptitle(
        "Grafik 6: Perbandingan Learning Rate per Epoch & Stabilitas Optimasi (ReduceLROnPlateau, factor=0.5, patience=5)",
        fontsize=12.0,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    p = out_dir / "06_learning_rate_per_epoch.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return p


# ----------------------------------------------------------------------------
# Grafik 7: Perbandingan 5-Fold Cross Validation & Subset N<30 vs N>=30
# ----------------------------------------------------------------------------
def buat_grafik_7(hA: pd.DataFrame, prA: pd.DataFrame, hB: pd.DataFrame, prB: pd.DataFrame, out_dir: Path) -> Path:
    def fold_table(h: pd.DataFrame, pr: pd.DataFrame) -> pd.DataFrame:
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
            rows.append(
                {
                    "fold": f,
                    "acc": acc,
                    "prec": mp * 100.0,
                    "rec": mr * 100.0,
                    "f1": mf1 * 100.0,
                    "val_loss_best": b_vloss,
                }
            )
        return pd.DataFrame(rows)

    tA = fold_table(hA, prA)
    tB = fold_table(hB, prB)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.4), gridspec_kw={"width_ratios": [1.35, 1.0, 1.0]})
    x = np.arange(5)
    w = 0.36

    # Panel A: Macro-F1 per Fold (D01 vs A00)
    b1 = ax1.bar(x - w / 2, tA["f1"], width=w, color=COL_A, label=f"{SHORT_A} (Mean {tA['f1'].mean():.2f}% ± {tA['f1'].std(ddof=1):.2f})")
    b2 = ax1.bar(x + w / 2, tB["f1"], width=w, color=COL_B, label=f"{SHORT_B} (Mean {tB['f1'].mean():.2f}% ± {tB['f1'].std(ddof=1):.2f})")
    ax1.axhline(tA["f1"].mean(), color=COL_A, linestyle="--", lw=1.2)
    ax1.axhline(tB["f1"].mean(), color=COL_B, linestyle=":", lw=1.2)
    for b, val in zip(b1, tA["f1"]):
        ax1.text(b.get_x() + b.get_width() / 2, val + 0.18, f"{val:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=COL_A)
    for b, val in zip(b2, tB["f1"]):
        ax1.text(b.get_x() + b.get_width() / 2, val + 0.18, f"{val:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=COL_B)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Fold {f}" for f in range(5)])
    ax1.set_ylim(92, 101.2)
    ax1.set_ylabel("Macro-F1 (%)")
    ax1.set_title("A. Macro-F1 per Fold (5-Fold CV)")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8)

    # Panel B: Validation Loss Terbaik per Fold
    b3 = ax2.bar(x - w / 2, tA["val_loss_best"], width=w, color=COL_A, label=f"{SHORT_A} (Mean {tA['val_loss_best'].mean():.3f})")
    b4 = ax2.bar(x + w / 2, tB["val_loss_best"], width=w, color=COL_B, label=f"{SHORT_B} (Mean {tB['val_loss_best'].mean():.3f})")
    for b, val in zip(b3, tA["val_loss_best"]):
        ax2.text(b.get_x() + b.get_width() / 2, val + 0.005, f"{val:.3f}", ha="center", va="bottom", fontsize=7.2, color=COL_A, fontweight="bold")
    for b, val in zip(b4, tB["val_loss_best"]):
        ax2.text(b.get_x() + b.get_width() / 2, val + 0.005, f"{val:.3f}", ha="center", va="bottom", fontsize=7.2, color=COL_B, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"Fold {f}" for f in range(5)])
    ax2.set_ylim(0, max(float(tA["val_loss_best"].max()), float(tB["val_loss_best"].max())) * 1.28)
    ax2.set_ylabel("Validation Loss (best epoch)")
    ax2.set_title("B. Validation Loss Terbaik per Fold")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8)

    # Panel C: Perbandingan Semua vs N<30 vs N>=30
    def sub_acc(pr: pd.DataFrame) -> list[float]:
        s_all = accuracy_score(pr["y_true"], pr["y_pred"]) * 100
        m_s = pr["n_frames"] < 30
        s_short = accuracy_score(pr.loc[m_s, "y_true"], pr.loc[m_s, "y_pred"]) * 100
        s_long = accuracy_score(pr.loc[~m_s, "y_true"], pr.loc[~m_s, "y_pred"]) * 100
        return [s_all, s_short, s_long]

    xs = np.arange(3)
    vA = sub_acc(prA)
    vB = sub_acc(prB)
    bs1 = ax3.bar(xs - w / 2, vA, width=w, color=COL_A, label=SHORT_A)
    bs2 = ax3.bar(xs + w / 2, vB, width=w, color=COL_B, label=SHORT_B)
    for b, val in zip(bs1, vA):
        ax3.text(b.get_x() + b.get_width() / 2, val + 0.15, f"{val:.2f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=COL_A)
    for b, val in zip(bs2, vB):
        ax3.text(b.get_x() + b.get_width() / 2, val + 0.15, f"{val:.2f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=COL_B)
    ax3.set_xticks(xs)
    ax3.set_xticklabels(["Semua\n(n=3104)", "Pendek N<30\n(n=1048)", "Panjang N≥30\n(n=2056)"])
    ax3.set_ylim(91, 100.5)
    ax3.set_ylabel("Pooled Accuracy (%)")
    ax3.set_title("C. Akurasi Berdasarkan Panjang Video")
    ax3.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax3.legend(loc="lower right", fontsize=8)

    fig.suptitle(f"Grafik 7: Perbandingan 5-Fold Cross Validation & Subset Panjang Video — {NAME_A} vs {NAME_B}", fontsize=12.0, fontweight="bold", y=1.02)
    fig.tight_layout()
    p = out_dir / "07_perbandingan_5_fold.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return p


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    WEB_CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    hA, prA, labels = load_run(RUN_A)
    hB, prB, _ = load_run(RUN_B)

    paths = [
        buat_grafik_1(hA, hB, OUT_DIR),
        buat_grafik_2(hA, hB, OUT_DIR),
        buat_grafik_3(hA, hB, OUT_DIR),
        buat_grafik_4(prA, prB, labels, OUT_DIR),
        buat_grafik_5(prA, prB, labels, OUT_DIR),
        buat_grafik_6(hA, hB, OUT_DIR),
        buat_grafik_7(hA, prA, hB, prB, OUT_DIR),
    ]

    for p in paths:
        shutil.copy2(p, WEB_CHARTS_DIR / p.name)
        print(f"OK: {p.name} ({p.stat().st_size / 1024:.1f} KB)")

    print(f"\nSemua 7 grafik perbandingan tersimpan di:\n  - {OUT_DIR}\n  - {WEB_CHARTS_DIR}")


if __name__ == "__main__":
    main()
