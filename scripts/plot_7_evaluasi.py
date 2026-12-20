"""
Membuat paket 7 grafik evaluasi anti-overfitting untuk model terbaik
(M11 / H_A00_m11_reference) pada penelitian SIBI.

Grafik yang dihasilkan di results/analysis/grafik_7/ (PNG, 300 dpi):
  1. 01_train_vs_val_loss.png            : Training Loss vs Validation Loss (5 fold + pembanding baseline)
  2. 02_train_vs_val_accuracy.png        : Training Acc vs Validation Acc (dibuat jika kolom train_acc ada di history.csv)
  3. 03_val_loss_per_epoch.png           : Validation Loss per Epoch + penanda min val_loss, best_epoch, & early stopping
  4. 04_confusion_matrix.png             : Confusion Matrix 29x29 ternormalisasi baris (%) + anotasi angka
  5. 05_precision_recall_f1_per_class.png: Precision, Recall, dan F1-Score per 29 kelas (urut F1)
  6. 06_learning_rate_per_epoch.png      : Learning Rate per Epoch (skala log) + respons val_loss saat LR turun
  7. 07_perbandingan_5_fold.png          : Perbandingan 5-Fold CV (Acc, Precision, Recall, F1, & Val Loss)

AMAN: Hanya membaca berkas di results/ dan menulis ke results/analysis/grafik_7/.
Tidak membuat data tiruan apabila suatu kolom (mis. train_acc) belum tersedia.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

BASE = Path(r"C:\Users\PENS\Documents\nia\skripshy")
RESULTS = BASE / "results"
OUT_DIR = RESULTS / "analysis" / "grafik_7"

H_A00_RUNS = [
    "H_A00_m11_reference",
    "H_A00_m11_reference_s7",
    "H_A00_m11_reference_s123",
    "H_A00_m11_reference_s2024",
    "H_A00_m11_reference_s99",
]
BASELINE_RUN = "H_01_main_model_lengkap"

plt.rcParams.update(
    {
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.5,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def muat_histories(runs: list[str], results_dir: Path) -> pd.DataFrame:
    frames = []
    for r in runs:
        hp = results_dir / r / "history.csv"
        if hp.exists():
            df = pd.read_csv(hp)
            df["run"] = r
            df["fold"] = df["fold"].astype(int)
            df["epoch"] = df["epoch"].astype(int)
            df["is_best"] = df["is_best"].astype(str).str.lower().isin(["true", "1", "yes"])
            frames.append(df)
    if not frames:
        raise SystemExit(f"GALAT: Tidak ada history.csv ditemukan untuk {runs}")
    return pd.concat(frames, ignore_index=True)


def muat_label_names(results_dir: Path) -> list[str]:
    for r in H_A00_RUNS:
        pc = results_dir / r / "per_class.csv"
        if pc.exists():
            return pd.read_csv(pc)["kelas"].astype(str).tolist()
    raise SystemExit("GALAT: Tidak menemukan per_class.csv untuk daftar nama kelas.")


# ----------------------------------------------------------------------------
# Grafik 1: Training Loss vs Validation Loss
# ----------------------------------------------------------------------------
def buat_grafik_1(h_a00: pd.DataFrame, h_base: pd.DataFrame | None, out_dir: Path) -> Path:
    use_raw = "train_loss_raw" in h_a00.columns
    tr_col = "train_loss_raw" if use_raw else "train_loss"
    tr_label = "Train loss (CE murni)" if use_raw else "Train loss (label smoothing 0,05)"

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2))
    axes_flat = axes.ravel()

    # 5 panel untuk Fold 0..4 (rata-rata 5 seed)
    n_seeds = h_a00["run"].nunique()
    for f in range(5):
        ax = axes_flat[f]
        sub = h_a00[h_a00["fold"] == f]
        agg = (
            sub.groupby("epoch")
            .agg(
                tr_m=(tr_col, "mean"),
                tr_s=(tr_col, "std"),
                va_m=("val_loss", "mean"),
                va_s=("val_loss", "std"),
                n=("run", "nunique"),
            )
            .reset_index()
        )
        # Tampilkan epoch yang didukung >=2 seed jika multi-seed (atau semua jika 1 seed)
        if n_seeds > 1:
            agg_plot = agg[agg["n"] >= 2] if (agg["n"] >= 2).any() else agg
        else:
            agg_plot = agg

        ep = agg_plot["epoch"].to_numpy()
        ax.plot(ep, agg_plot["tr_m"], "--", lw=1.8, color="#1f77b4", label=tr_label)
        ax.plot(ep, agg_plot["va_m"], "-", lw=2.0, color="#d62728", label="Val loss (CE murni)")
        if n_seeds > 1:
            ax.fill_between(ep, agg_plot["tr_m"] - agg_plot["tr_s"].fillna(0), agg_plot["tr_m"] + agg_plot["tr_s"].fillna(0), color="#1f77b4", alpha=0.14)
            ax.fill_between(ep, agg_plot["va_m"] - agg_plot["va_s"].fillna(0), agg_plot["va_m"] + agg_plot["va_s"].fillna(0), color="#d62728", alpha=0.16)
        ket_seed_1 = f"rata-rata {n_seeds} seed" if n_seeds > 1 else "seed 42"
        ax.set_title(f"M11 (A00) — Fold {f} ({ket_seed_1})")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_ylim(0, max(2.4, float(agg_plot["tr_m"].max()) * 1.05))
        ax.grid(True, linestyle="--", alpha=0.35)
        if f == 0:
            ax.legend(loc="upper right")

    # Panel ke-6: Perbandingan rata-rata 5 fold M11 vs Baseline 01_main_model_lengkap
    ax = axes_flat[5]
    agg_m11 = h_a00.groupby("epoch").agg(tr_m=(tr_col, "mean"), va_m=("val_loss", "mean"), n=("fold", "count")).reset_index()
    min_m11 = 5 if n_seeds > 1 else 3
    agg_m11 = agg_m11[agg_m11["n"] >= min_m11] if (agg_m11["n"] >= min_m11).any() else agg_m11
    ax.plot(agg_m11["epoch"], agg_m11["va_m"], "-", lw=2.2, color="#2ca02c", label="M11 (A00) — Val loss")
    ax.plot(agg_m11["epoch"], agg_m11["tr_m"], "--", lw=1.6, color="#2ca02c", alpha=0.7, label="M11 (A00) — Train loss")
    if h_base is not None:
        agg_b = h_base.groupby("epoch").agg(tr_m=("train_loss", "mean"), va_m=("val_loss", "mean"), n=("fold", "count")).reset_index()
        agg_b = agg_b[agg_b["n"] >= 3]
        ax.plot(agg_b["epoch"], agg_b["va_m"], "-", lw=2.2, color="#d62728", label="Baseline 01 — Val loss (overfit)")
        ax.plot(agg_b["epoch"], agg_b["tr_m"], "--", lw=1.6, color="#d62728", alpha=0.65, label="Baseline 01 — Train loss")
    ax.set_title("Perbandingan Rata-rata: M11 vs Baseline 01")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_ylim(0, 2.4)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8)

    catatan = (
        ""
        if use_raw
        else "\nCatatan: Train loss M11 memakai label smoothing 0,05 (lantai ~0,36), sedangkan Val loss memakai Cross-Entropy murni."
    )
    fig.suptitle(f"Grafik 1: Training Loss vs Validation Loss (5-Fold Signer-Independent){catatan}", fontsize=12, y=1.02)
    fig.tight_layout()
    p = out_dir / "01_train_vs_val_loss.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return p


# ----------------------------------------------------------------------------
# Grafik 2: Training Accuracy vs Validation Accuracy (hanya jika train_acc ada)
# ----------------------------------------------------------------------------
def buat_grafik_2(h_a00: pd.DataFrame, out_dir: Path) -> Path | None:
    if "train_acc" not in h_a00.columns or h_a00["train_acc"].dropna().empty:
        print("[INFO] Grafik 2 dilewati: kolom 'train_acc' belum ada di history.csv (tidak membuat data tiruan).")
        return None

    h_acc = h_a00.dropna(subset=["train_acc"]).copy()
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2))
    axes_flat = axes.ravel()
    n_seeds = h_acc["run"].nunique()
    ket_seed = f"rata-rata {n_seeds} seed" if n_seeds > 1 else "seed 42"

    for f in range(5):
        ax = axes_flat[f]
        sub = h_acc[h_acc["fold"] == f]
        agg = (
            sub.groupby("epoch")
            .agg(
                tr_m=("train_acc", "mean"),
                tr_s=("train_acc", "std"),
                va_m=("val_acc", "mean"),
                va_s=("val_acc", "std"),
                n=("run", "nunique"),
            )
            .reset_index()
        )
        if n_seeds > 1:
            agg = agg[agg["n"] >= 2] if (agg["n"] >= 2).any() else agg
        ep = agg["epoch"].to_numpy()
        ax.plot(ep, agg["tr_m"] * 100, "--", lw=1.8, color="#1f77b4", label="Train Accuracy")
        ax.plot(ep, agg["va_m"] * 100, "-", lw=2.0, color="#2ca02c", label="Val Accuracy")
        if n_seeds > 1:
            ax.fill_between(ep, (agg["tr_m"] - agg["tr_s"].fillna(0)) * 100, (agg["tr_m"] + agg["tr_s"].fillna(0)) * 100, color="#1f77b4", alpha=0.14)
            ax.fill_between(ep, (agg["va_m"] - agg["va_s"].fillna(0)) * 100, (agg["va_m"] + agg["va_s"].fillna(0)) * 100, color="#2ca02c", alpha=0.16)
        ax.set_title(f"M11 (A00) — Fold {f} ({ket_seed})")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(45, 102)
        ax.grid(True, linestyle="--", alpha=0.35)
        if f == 0:
            ax.legend(loc="lower right")

    ax = axes_flat[5]
    agg_all = h_acc.groupby("epoch").agg(tr_m=("train_acc", "mean"), va_m=("val_acc", "mean"), n=("fold", "count")).reset_index()
    min_cnt = 5 if n_seeds > 1 else 3
    agg_all = agg_all[agg_all["n"] >= min_cnt] if (agg_all["n"] >= min_cnt).any() else agg_all
    ep = agg_all["epoch"].to_numpy()
    gap_akhir = float((agg_all["tr_m"].iloc[-1] - agg_all["va_m"].iloc[-1]) * 100)
    ax.plot(ep, agg_all["tr_m"] * 100, "--", lw=2.0, color="#1f77b4", label="Train Acc (mean 5 fold)")
    ax.plot(ep, agg_all["va_m"] * 100, "-", lw=2.2, color="#2ca02c", label="Val Acc (mean 5 fold)")
    ax.fill_between(ep, agg_all["va_m"] * 100, agg_all["tr_m"] * 100, color="#ff7f0e", alpha=0.18, label=f"Generalization gap (akhir: {gap_akhir:+.1f} pp)")
    ax.set_title(f"Rata-rata 5 Fold & Generalization Gap ({ket_seed})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(45, 102)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right")

    fig.suptitle("Grafik 2: Training Accuracy vs Validation Accuracy (M11 / A00)", fontsize=12, y=1.01)
    fig.tight_layout()
    p = out_dir / "02_train_vs_val_accuracy.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return p


# ----------------------------------------------------------------------------
# Grafik 3: Validation Loss per Epoch (dengan penanda min loss, best_epoch, early stop)
# ----------------------------------------------------------------------------
def buat_grafik_3(h_a00: pd.DataFrame, out_dir: Path) -> Path:
    s42 = h_a00[h_a00["run"] == "H_A00_m11_reference"]
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2))
    axes_flat = axes.ravel()

    for f in range(5):
        ax = axes_flat[f]
        g = s42[s42["fold"] == f].sort_values("epoch")
        ep = g["epoch"].to_numpy()
        vl = g["val_loss"].to_numpy()
        ax.plot(ep, vl, "-", lw=2.0, color="#1f77b4", label="Val loss (seed 42)")

        idx_min = int(np.argmin(vl))
        best_rows = g[g["is_best"]]
        b_row = best_rows.iloc[-1]
        stop_ep = int(ep[-1])

        ax.scatter([ep[idx_min]], [vl[idx_min]], s=65, color="#2ca02c", zorder=5,
                   label=f"Min val loss (ep {ep[idx_min]}: {vl[idx_min]:.3f})")
        ax.scatter([b_row["epoch"]], [b_row["val_loss"]], marker="*", s=130, color="#ff7f0e", edgecolor="black", lw=0.6, zorder=6,
                   label=f"Best val F1 (ep {int(b_row['epoch'])}: {b_row['val_loss']:.3f})")
        ax.axvline(stop_ep, color="#d62728", linestyle=":", lw=1.6, label=f"Early stop (ep {stop_ep})")

        ax.set_title(f"Fold {f} — Val Loss & Early Stopping")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation Loss")
        ax.set_ylim(0, max(1.05, float(vl.max()) * 1.1))
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="upper right", fontsize=7.5)

    # Panel 6: Semua 5 fold rata-rata 5 seed
    ax = axes_flat[5]
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for f in range(5):
        sub = h_a00[h_a00["fold"] == f]
        agg = sub.groupby("epoch").agg(va_m=("val_loss", "mean"), n=("run", "nunique")).reset_index()
        agg = agg[agg["n"] >= 2]
        ax.plot(agg["epoch"], agg["va_m"], lw=1.8, color=colors[f], label=f"Fold {f}")
    ax.set_title("Semua 5 Fold (rata-rata 5 seed)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Loss")
    ax.set_ylim(0, 1.05)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8)

    fig.suptitle("Grafik 3: Validation Loss per Epoch & Penentuan Epoch Terbaik (M11 / A00)", fontsize=12, y=1.01)
    fig.tight_layout()
    p = out_dir / "03_val_loss_per_epoch.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return p


# ----------------------------------------------------------------------------
# Grafik 4: Confusion Matrix 29x29 (gabungan 5 seed, ternormalisasi baris %)
# ----------------------------------------------------------------------------
def buat_grafik_4(results_dir: Path, labels: list[str], out_dir: Path) -> Path:
    C = len(labels)
    cm_tot = np.zeros((C, C), dtype=np.int64)
    n_runs = 0
    for r in H_A00_RUNS:
        pr_p = results_dir / r / "predictions.csv"
        if pr_p.exists():
            pr = pd.read_csv(pr_p)
            cm_tot += confusion_matrix(pr["y_true"], pr["y_pred"], labels=list(range(C)))
            n_runs += 1

    pct = 100.0 * cm_tot / np.maximum(cm_tot.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(14.5, 12.5))
    im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(C))
    ax.set_yticks(range(C))
    ax.set_xticklabels(labels, rotation=90, fontsize=8.5)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("Kelas Prediksi", fontsize=10.5)
    ax.set_ylabel("Kelas Sebenarnya", fontsize=10.5)
    ax.set_title(f"Grafik 4: Confusion Matrix Ternormalisasi per Baris (%) — M11 / A00 ({n_runs} Seed × 5 Fold)", fontsize=12, pad=12)

    # Tulis persentase pada sel dengan nilai >= 0.5% agar terbaca rapi
    for i in range(C):
        for j in range(C):
            val = pct[i, j]
            if val >= 0.5:
                txt = f"{val:.1f}" if i == j else f"{val:.1f}"
                color = "white" if val >= 55 else ("#1a1a1a" if i == j else "#b22222")
                weight = "bold" if i == j else "normal"
                ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=6.8, fontweight=weight)

    cbar = fig.colorbar(im, ax=ax, fraction=0.036, pad=0.02)
    cbar.set_label("Persentase Recall / Konfusi (%)")
    fig.tight_layout()
    p = out_dir / "04_confusion_matrix.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return p


# ----------------------------------------------------------------------------
# Grafik 5: Precision, Recall, dan F1-Score per Class (29 kelas, urut F1)
# ----------------------------------------------------------------------------
def buat_grafik_5(results_dir: Path, labels: list[str], out_dir: Path) -> Path:
    C = len(labels)
    per_seed = []
    for r in H_A00_RUNS:
        pr = pd.read_csv(results_dir / r / "predictions.csv")
        p_arr, r_arr, f_arr, _ = precision_recall_fscore_support(
            pr["y_true"], pr["y_pred"], labels=list(range(C)), zero_division=0
        )
        per_seed.append(np.stack([p_arr, r_arr, f_arr], axis=0) * 100.0)
    arr = np.stack(per_seed, axis=0)  # (S, 3, C)
    mean_m = arr.mean(axis=0)  # (3, C)

    df = pd.DataFrame(
        {
            "kelas": labels,
            "precision": mean_m[0],
            "recall": mean_m[1],
            "f1": mean_m[2],
        }
    ).sort_values("f1", ascending=True).reset_index(drop=True)

    y_pos = np.arange(C)
    h = 0.27
    fig, ax = plt.subplots(figsize=(11.5, 11.0))
    ax.barh(y_pos + h, df["precision"], height=h, color="#4c78a8", label="Precision")
    ax.barh(y_pos, df["recall"], height=h, color="#f58518", label="Recall")
    ax.barh(y_pos - h, df["f1"], height=h, color="#54a24b", label="F1-Score")

    macro_f1 = float(df["f1"].mean())
    ax.axvline(macro_f1, color="#222222", linestyle="--", lw=1.3, label=f"Rata-rata Macro-F1 ({macro_f1:.2f}%)")

    for i, row in df.iterrows():
        ax.text(row["f1"] + 0.15, i - h, f"{row['f1']:.1f}%", va="center", ha="left", fontsize=7.5, color="#2b6e24", fontweight="bold")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["kelas"], fontsize=9)
    ax.set_xlim(85, 102.2)
    ax.set_xlabel("Skor Metrik (%) — sumbu dimulai dari 85% agar perbedaan terlihat jelas")
    ax.set_title("Grafik 5: Precision, Recall, dan F1-Score per Kelas (M11 / A00, Rata-rata 5 Seed)", fontsize=11.5)
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right")
    fig.tight_layout()
    p = out_dir / "05_precision_recall_f1_per_class.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return p


# ----------------------------------------------------------------------------
# Grafik 6: Learning Rate per Epoch + Respons Val Loss saat LR Turun
# ----------------------------------------------------------------------------
def buat_grafik_6(h_a00: pd.DataFrame, out_dir: Path) -> Path:
    s42 = h_a00[h_a00["run"] == "H_A00_m11_reference"]
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.2))

    # Panel A: LR step plot 5 fold (skala log)
    for f in range(5):
        g = s42[s42["fold"] == f].sort_values("epoch")
        ax1.step(g["epoch"], g["lr"], where="post", lw=2.0, color=colors[f], label=f"Fold {f}")
    ax1.set_yscale("log")
    ax1.set_title("A. Jadwal Learning Rate per Fold (M11, Seed 42)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Learning Rate (skala log)")
    ax1.grid(True, which="both", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower left")

    # Panel B: Contoh respons Val Loss & Val F1 saat LR diturunkan (Fold 0 & Fold 2)
    for idx, f in enumerate([0, 2]):
        g = s42[s42["fold"] == f].sort_values("epoch")
        ep = g["epoch"].to_numpy()
        lrs = g["lr"].to_numpy()
        col = colors[f]
        ax2.plot(ep, g["val_loss"], "-", lw=2.0, color=col, label=f"Val loss Fold {f}")
        drops = [ep[i] for i in range(1, len(lrs)) if lrs[i] < lrs[i - 1] * (1 - 1e-9)]
        for k, d_ep in enumerate(drops):
            ax2.axvline(d_ep, color=col, linestyle="--", alpha=0.55, lw=1.2,
                        label=f"LR turun Fold {f} (ep {', '.join(map(str, drops))})" if k == 0 else None)
    ax2.set_title("B. Respons Validation Loss saat LR Diturunkan (Fold 0 & 2)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation Loss")
    ax2.set_ylim(0, 1.05)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8)

    fig.suptitle("Grafik 6: Learning Rate per Epoch & Stabilitas Optimasi (ReduceLROnPlateau, factor=0,5, patience=5)", fontsize=11.5, y=1.02)
    fig.tight_layout()
    p = out_dir / "06_learning_rate_per_epoch.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return p


# ----------------------------------------------------------------------------
# Grafik 7: Perbandingan Hasil 5-Fold Cross Validation
# ----------------------------------------------------------------------------
def buat_grafik_7(results_dir: Path, h_a00: pd.DataFrame, out_dir: Path) -> Path:
    rows = []
    for r in H_A00_RUNS:
        pr = pd.read_csv(results_dir / r / "predictions.csv")
        hr = h_a00[h_a00["run"] == r]
        C = int(max(pr["y_true"].max(), pr["y_pred"].max())) + 1
        for f in range(5):
            pf = pr[pr["fold"] == f]
            acc = accuracy_score(pf["y_true"], pf["y_pred"]) * 100.0
            mp, mr, mf1, _ = precision_recall_fscore_support(
                pf["y_true"], pf["y_pred"], labels=list(range(C)), average="macro", zero_division=0
            )
            hf = hr[hr["fold"] == f].sort_values("epoch")
            best_rows = hf[hf["is_best"]]
            b_vloss = float(best_rows["val_loss"].iloc[-1]) if len(best_rows) else float(hf["val_loss"].min())
            rows.append(
                {
                    "run": r,
                    "fold": f,
                    "accuracy": acc,
                    "precision": mp * 100.0,
                    "recall": mr * 100.0,
                    "f1": mf1 * 100.0,
                    "val_loss_best": b_vloss,
                }
            )
    df = pd.DataFrame(rows)
    agg_m = df.groupby("fold")[["accuracy", "precision", "recall", "f1", "val_loss_best"]].mean()
    agg_s = df.groupby("fold")[["accuracy", "precision", "recall", "f1", "val_loss_best"]].std(ddof=1)

    summary_out = pd.DataFrame(
        {
            "fold": agg_m.index,
            "acc_mean": agg_m["accuracy"].round(2),
            "acc_sd": agg_s["accuracy"].round(2),
            "precision_mean": agg_m["precision"].round(2),
            "precision_sd": agg_s["precision"].round(2),
            "recall_mean": agg_m["recall"].round(2),
            "recall_sd": agg_s["recall"].round(2),
            "f1_mean": agg_m["f1"].round(2),
            "f1_sd": agg_s["f1"].round(2),
            "val_loss_best_mean": agg_m["val_loss_best"].round(4),
            "val_loss_best_sd": agg_s["val_loss_best"].round(4),
        }
    )
    summary_out.to_csv(out_dir / "ringkasan_5_fold.csv", index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.2), gridspec_kw={"width_ratios": [1.85, 1.0]})

    x = np.arange(5)
    w = 0.19
    metrik = [
        ("accuracy", "Accuracy", "#4c78a8"),
        ("precision", "Macro-Precision", "#f58518"),
        ("recall", "Macro-Recall", "#72b7b2"),
        ("f1", "Macro-F1", "#54a24b"),
    ]
    for k, (col, lbl, clr) in enumerate(metrik):
        offset = (k - 1.5) * w
        bars = ax1.bar(x + offset, agg_m[col], width=w, yerr=agg_s[col], capsize=3, color=clr, label=lbl, alpha=0.92)
        if col == "f1":
            for b, val, sd in zip(bars, agg_m[col], agg_s[col]):
                ax1.text(b.get_x() + b.get_width() / 2, val + sd + 0.25, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    mean_acc = float(agg_m["accuracy"].mean())
    ax1.axhline(mean_acc, color="#222222", linestyle="--", lw=1.2, label=f"Rata-rata 5 Fold ({mean_acc:.2f}%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Fold {f}" for f in range(5)])
    ax1.set_ylim(88, 102.0)
    ax1.set_ylabel("Skor (%) — error bar = ±SD antar 5 seed")
    ax1.set_title("A. Metrik Klasifikasi per Fold (5 Seed)")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", ncol=2, fontsize=8)

    # Panel B: Validation Loss pada epoch terbaik per Fold
    bars2 = ax2.bar(x, agg_m["val_loss_best"], yerr=agg_s["val_loss_best"], capsize=4, color="#e45756", alpha=0.88, width=0.55)
    for b, val, sd in zip(bars2, agg_m["val_loss_best"], agg_s["val_loss_best"]):
        ax2.text(b.get_x() + b.get_width() / 2, val + sd + 0.008, f"{val:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"Fold {f}" for f in range(5)])
    ax2.set_ylim(0, max(0.30, float((agg_m["val_loss_best"] + agg_s["val_loss_best"]).max()) * 1.25))
    ax2.set_ylabel("Validation Loss (pada best epoch)")
    ax2.set_title("B. Validation Loss Terbaik per Fold (±SD)")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("Grafik 7: Konsistensi 5-Fold Signer-Independent Cross Validation (M11 / A00)", fontsize=12, y=1.02)
    fig.tight_layout()
    p = out_dir / "07_perbandingan_5_fold.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return p


def main() -> None:
    ap = argparse.ArgumentParser(description="Buat 7 grafik evaluasi anti-overfitting model M11.")
    ap.add_argument("--results-dir", type=Path, default=RESULTS)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument(
        "--history-prefix",
        default=None,
        help="Opsional awalan folder run yang punya kolom train_acc & train_loss_raw (mis. H2_A00_m11_reference) untuk Grafik 1 & 2.",
    )
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    h_a00 = muat_histories(H_A00_RUNS, args.results_dir)

    # Jika --history-prefix diberikan (atau folder H2_A00_m11_reference* sudah ada), pakai untuk Grafik 1 & 2
    h_curve = h_a00
    pref = args.history_prefix
    if pref is None:
        auto_h2 = sorted(
            d.name for d in args.results_dir.iterdir()
            if d.is_dir() and d.name.startswith("H2_A00_m11_reference") and (d / "history.csv").exists()
        )
        if auto_h2:
            h_curve = muat_histories(auto_h2, args.results_dir)
            print(f"[INFO] Menggunakan {len(auto_h2)} run H2 untuk Grafik 1 & 2: {auto_h2}")
    else:
        matched = sorted(
            d.name for d in args.results_dir.iterdir()
            if d.is_dir() and d.name.startswith(pref) and (d / "history.csv").exists()
        )
        if not matched:
            raise SystemExit(f"GALAT: Tidak ada folder berawalan '{pref}' dengan history.csv di {args.results_dir}")
        h_curve = muat_histories(matched, args.results_dir)
        print(f"[INFO] Menggunakan {len(matched)} run ({pref}*) untuk Grafik 1 & 2: {matched}")

    h_base = muat_histories([BASELINE_RUN], args.results_dir) if (args.results_dir / BASELINE_RUN / "history.csv").exists() else None
    labels = muat_label_names(args.results_dir)

    dibuat = []
    dibuat.append(buat_grafik_1(h_curve, h_base, args.out_dir))
    g2 = buat_grafik_2(h_curve, args.out_dir)
    if g2 is not None:
        dibuat.append(g2)
    dibuat.append(buat_grafik_3(h_a00, args.out_dir))
    dibuat.append(buat_grafik_4(args.results_dir, labels, args.out_dir))
    dibuat.append(buat_grafik_5(args.results_dir, labels, args.out_dir))
    dibuat.append(buat_grafik_6(h_a00, args.out_dir))
    dibuat.append(buat_grafik_7(args.results_dir, h_a00, args.out_dir))

    print(f"\nSelesai membuat {len(dibuat)} grafik di {args.out_dir}:")
    for p in dibuat:
        print(f"  - {p.name} ({p.stat().st_size:,} bytes)")
    print(f"  - ringkasan_5_fold.csv")


if __name__ == "__main__":
    main()
