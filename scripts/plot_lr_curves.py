"""
Bagian B4: Membuat grafik learning rate, kurva loss, kurva val F1, dan tabel ringkasan
dari berkas results/<run>/history.csv.

Grafik yang dihasilkan (PNG, dpi 200) di --out-dir (default results/analysis/lr/):
  1. lr_per_epoch.png      : LR terhadap epoch (skala log, step plot), 1 garis/fold, 1 panel/run.
  2. loss_per_epoch.png    : Train loss & Val loss terhadap epoch per fold
                             (dirata-ratakan antar seed jika ada beberapa seed dengan prefix sama).
  3. val_f1_per_epoch.png  : Val F1 terhadap epoch dengan penanda epoch terbaik & epoch berhenti.

Tabel CSV yang dihasilkan di --out-dir:
  - ringkasan_lr_per_run.csv  : lr awal, jumlah penurunan lr, lr terakhir, epoch pertama lr turun,
                                epoch terbaik, dan epoch berhenti per run.
  - ringkasan_lr_per_fold.csv : rincian yang sama per (run, fold).

Jika tidak ditemukan berkas history.csv, skrip berhenti dengan pesan jelas
dan TIDAK membuat data tiruan.
"""
from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(r"C:\Users\PENS\Documents\nia\skripshy")
DEFAULT_RESULTS = BASE / "results"
DEFAULT_OUT = DEFAULT_RESULTS / "analysis" / "lr"
SEED_SUFFIX = re.compile(r"_s\d+$")

REQUIRED_COLS = {"fold", "epoch", "lr", "train_loss", "val_loss", "val_acc", "val_f1", "is_best"}


def cari_history(results_dir: Path, runs: list[str] | None, prefix: str | None) -> list[tuple[str, Path]]:
    """Kumpulkan pasangan (nama_run, path_history_csv) yang valid."""
    if not results_dir.exists():
        raise SystemExit(f"GALAT: Folder results tidak ditemukan: {results_dir}")

    kandidat: list[tuple[str, Path]] = []
    if runs:
        for r in runs:
            hp = results_dir / r / "history.csv"
            if not hp.exists():
                raise SystemExit(
                    f"GALAT: history.csv belum ada untuk run '{r}' ({hp}).\n"
                    "Jalankan training dengan argumen --save-history terlebih dahulu."
                )
            kandidat.append((r, hp))
        return kandidat

    for d in sorted(results_dir.iterdir(), key=lambda p: p.name.lower()):
        if not d.is_dir():
            continue
        if prefix and not d.name.startswith(prefix):
            continue
        hp = d / "history.csv"
        if hp.exists():
            kandidat.append((d.name, hp))

    if not kandidat:
        ket_prefix = f" dengan awalan '{prefix}'" if prefix else ""
        raise SystemExit(
            f"BELUM ADA DATA: Tidak ditemukan berkas history.csv di {results_dir}{ket_prefix}.\n"
            "Jalankan training ulang dengan --save-history (mis. daftar perintah Bagian B3) terlebih dahulu.\n"
            "Skrip dihentikan tanpa membuat data tiruan."
        )
    return kandidat


def baca_history(run_name: str, path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    kurang = REQUIRED_COLS - set(df.columns)
    if kurang:
        raise SystemExit(f"GALAT: Kolom wajib hilang di {path}: {sorted(kurang)}")
    if df.empty:
        raise SystemExit(f"GALAT: Berkas {path} kosong (0 baris).")
    df = df.copy()
    df["run"] = run_name
    df["fold"] = df["fold"].astype(int)
    df["epoch"] = df["epoch"].astype(int)
    df["lr"] = df["lr"].astype(float)
    df["is_best"] = df["is_best"].astype(str).str.lower().isin(["true", "1", "yes"])
    return df.sort_values(["fold", "epoch"]).reset_index(drop=True)


def hitung_ringkasan(all_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hitung ringkasan LR & epoch berhenti per (run, fold) dan agregat per run."""
    fold_rows = []
    for (run, fold), g in all_df.groupby(["run", "fold"], sort=False):
        g = g.sort_values("epoch")
        lrs = g["lr"].to_numpy(float)
        eps = g["epoch"].to_numpy(int)

        # Hitung penurunan LR (ketika lr[t] < lr[t-1] dengan toleransi floating point)
        turun_idx = [i for i in range(1, len(lrs)) if lrs[i] < lrs[i - 1] * (1.0 - 1e-9)]
        n_turun = len(turun_idx)
        ep_pertama_turun = int(eps[turun_idx[0]]) if turun_idx else np.nan

        best_rows = g[g["is_best"]]
        ep_terbaik = int(best_rows["epoch"].iloc[-1]) if len(best_rows) else int(g.loc[g["val_f1"].idxmax(), "epoch"])
        val_f1_terbaik = float(best_rows["val_f1"].iloc[-1]) if len(best_rows) else float(g["val_f1"].max())
        ep_berhenti = int(eps[-1])

        fold_rows.append(
            {
                "run": run,
                "fold": int(fold),
                "lr_awal": float(lrs[0]),
                "jumlah_penurunan_lr": int(n_turun),
                "lr_terakhir": float(lrs[-1]),
                "epoch_lr_pertama_turun": ep_pertama_turun,
                "epoch_terbaik": ep_terbaik,
                "epoch_berhenti": ep_berhenti,
                "val_f1_terbaik": round(val_f1_terbaik, 4),
            }
        )

    df_fold = pd.DataFrame(fold_rows)

    def fmt_rentang(series: pd.Series) -> str:
        s = series.dropna()
        if s.empty:
            return "tidak turun"
        lo, hi = int(s.min()), int(s.max())
        return f"{lo}" if lo == hi else f"{lo}-{hi}"

    run_rows = []
    for run, g in df_fold.groupby("run", sort=False):
        ep_turun = g["epoch_lr_pertama_turun"].dropna()
        run_rows.append(
            {
                "run": run,
                "n_fold": int(len(g)),
                "lr_awal": float(g["lr_awal"].iloc[0]),
                "jumlah_penurunan_lr_mean": round(float(g["jumlah_penurunan_lr"].mean()), 2),
                "jumlah_penurunan_lr_rentang": fmt_rentang(g["jumlah_penurunan_lr"]),
                "lr_terakhir_min": float(g["lr_terakhir"].min()),
                "lr_terakhir_max": float(g["lr_terakhir"].max()),
                "epoch_lr_pertama_turun_mean": round(float(ep_turun.mean()), 2) if len(ep_turun) else np.nan,
                "epoch_lr_pertama_turun_rentang": fmt_rentang(g["epoch_lr_pertama_turun"]),
                "epoch_terbaik_mean": round(float(g["epoch_terbaik"].mean()), 2),
                "epoch_terbaik_rentang": fmt_rentang(g["epoch_terbaik"]),
                "epoch_berhenti_mean": round(float(g["epoch_berhenti"].mean()), 2),
                "epoch_berhenti_rentang": fmt_rentang(g["epoch_berhenti"]),
            }
        )
    df_run = pd.DataFrame(run_rows)
    return df_run, df_fold


def plot_lr_step(all_df: pd.DataFrame, out_path: Path) -> None:
    """Grafik 1: LR terhadap epoch (skala log, step plot), 1 garis/fold, 1 panel/run."""
    runs = list(all_df["run"].drop_duplicates())
    n = len(runs)
    ncols = min(2, n)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.5 * ncols, 3.8 * nrows), squeeze=False)

    for idx, run in enumerate(runs):
        ax = axes[idx // ncols][idx % ncols]
        sub = all_df[all_df["run"] == run]
        for fold, g in sub.groupby("fold"):
            g = g.sort_values("epoch")
            ax.step(g["epoch"], g["lr"], where="post", linewidth=1.6, alpha=0.9, label=f"Fold {fold}")
        ax.set_yscale("log")
        ax.set_title(run, fontsize=10)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Learning Rate (skala log)")
        ax.grid(True, which="both", linestyle="--", alpha=0.35)
        ax.legend(fontsize=8, loc="lower left")

    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")

    fig.suptitle("Grafik 1: Learning Rate terhadap Epoch per Fold", fontsize=12, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_loss_curves(all_df: pd.DataFrame, out_path: Path) -> None:
    """Grafik 2: Train loss & val loss terhadap epoch per fold (rata-rata antar seed bila ada)."""
    df = all_df.copy()
    df["grup"] = df["run"].map(lambda r: SEED_SUFFIX.sub("", r))
    grups = list(df["grup"].drop_duplicates())
    folds_all = sorted(df["fold"].unique())

    nrows = len(grups)
    ncols = len(folds_all)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 3.4 * nrows), squeeze=False)

    for r_i, grup in enumerate(grups):
        sub_g = df[df["grup"] == grup]
        n_seeds = int(sub_g["run"].nunique())
        for c_i, fold in enumerate(folds_all):
            ax = axes[r_i][c_i]
            sub_f = sub_g[sub_g["fold"] == fold]
            if sub_f.empty:
                ax.axis("off")
                continue

            agg = (
                sub_f.groupby("epoch")
                .agg(
                    tr_mean=("train_loss", "mean"),
                    tr_sd=("train_loss", "std"),
                    va_mean=("val_loss", "mean"),
                    va_sd=("val_loss", "std"),
                    n_run=("run", "nunique"),
                )
                .reset_index()
            )
            ep = agg["epoch"].to_numpy()
            ax.plot(ep, agg["tr_mean"], linestyle="--", linewidth=1.6, color="#1f77b4", label="Train loss")
            ax.plot(ep, agg["va_mean"], linestyle="-", linewidth=1.8, color="#d62728", label="Val loss")
            if n_seeds > 1:
                tr_sd = agg["tr_sd"].fillna(0.0).to_numpy()
                va_sd = agg["va_sd"].fillna(0.0).to_numpy()
                ax.fill_between(ep, agg["tr_mean"] - tr_sd, agg["tr_mean"] + tr_sd, color="#1f77b4", alpha=0.15)
                ax.fill_between(ep, agg["va_mean"] - va_sd, agg["va_mean"] + va_sd, color="#d62728", alpha=0.15)

            ket_seed = f" (rata-rata {n_seeds} seed)" if n_seeds > 1 else ""
            ax.set_title(f"{grup} | Fold {fold}{ket_seed}", fontsize=9)
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Loss")
            ax.grid(True, linestyle="--", alpha=0.35)
            if r_i == 0 and c_i == 0:
                ax.legend(fontsize=8)

    fig.suptitle("Grafik 2: Kurva Train Loss & Val Loss per Fold", fontsize=12, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_val_f1(all_df: pd.DataFrame, out_path: Path) -> None:
    """Grafik 3: Val F1 terhadap epoch dengan penanda epoch terbaik & epoch berhenti."""
    runs = list(all_df["run"].drop_duplicates())
    n = len(runs)
    ncols = min(2, n)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.5 * ncols, 4.0 * nrows), squeeze=False)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for idx, run in enumerate(runs):
        ax = axes[idx // ncols][idx % ncols]
        sub = all_df[all_df["run"] == run]
        for k, (fold, g) in enumerate(sub.groupby("fold")):
            g = g.sort_values("epoch")
            col = colors[k % len(colors)]
            ax.plot(g["epoch"], g["val_f1"], linewidth=1.5, color=col, alpha=0.9, label=f"Fold {fold}")

            best_rows = g[g["is_best"]]
            b_row = best_rows.iloc[-1] if len(best_rows) else g.loc[g["val_f1"].idxmax()]
            s_row = g.iloc[-1]

            ax.scatter(
                [b_row["epoch"]],
                [b_row["val_f1"]],
                marker="*",
                s=95,
                color=col,
                edgecolor="black",
                linewidth=0.6,
                zorder=5,
                label="Epoch terbaik (*)" if k == 0 else None,
            )
            ax.scatter(
                [s_row["epoch"]],
                [s_row["val_f1"]],
                marker="X",
                s=55,
                color=col,
                edgecolor="black",
                linewidth=0.5,
                zorder=5,
                label="Epoch berhenti (X)" if k == 0 else None,
            )

        ax.set_title(run, fontsize=10)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation Macro-F1")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=7.5, loc="lower right", ncol=2)

    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")

    fig.suptitle("Grafik 3: Validation Macro-F1 terhadap Epoch (Terbaik=* , Berhenti=X)", fontsize=12, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot kurva LR, loss, dan val F1 dari history.csv.")
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--runs", nargs="*", default=None, help="Daftar nama run tertentu (opsional).")
    ap.add_argument("--prefix", default=None, help="Filter awalan nama folder run (mis. H_).")
    args = ap.parse_args()

    daftar = cari_history(args.results_dir, args.runs, args.prefix)
    frames = [baca_history(nama, p) for nama, p in daftar]
    all_df = pd.concat(frames, ignore_index=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df_run, df_fold = hitung_ringkasan(all_df)
    p_run_csv = args.out_dir / "ringkasan_lr_per_run.csv"
    p_fold_csv = args.out_dir / "ringkasan_lr_per_fold.csv"
    df_run.to_csv(p_run_csv, index=False)
    df_fold.to_csv(p_fold_csv, index=False)

    p_lr = args.out_dir / "lr_per_epoch.png"
    p_loss = args.out_dir / "loss_per_epoch.png"
    p_f1 = args.out_dir / "val_f1_per_epoch.png"
    plot_lr_step(all_df, p_lr)
    plot_loss_curves(all_df, p_loss)
    plot_val_f1(all_df, p_f1)

    print(f"=== RINGKASAN KURVA LR & EPOCH ({len(daftar)} run) ===")
    print(df_run.to_string(index=False))
    print(f"\nBerkas tersimpan di: {args.out_dir}")
    print(f"  - {p_run_csv.name}")
    print(f"  - {p_fold_csv.name}")
    print(f"  - {p_lr.name}")
    print(f"  - {p_loss.name}")
    print(f"  - {p_f1.name}")


if __name__ == "__main__":
    main()
