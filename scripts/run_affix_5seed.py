r"""
Validasi 5-Seed Affix (18 Kelas Imbuhan SIBI):
  - M11 Duplicate (D01_affix_m11_dup_s{seed}) pada features_affix/features_norm_dup.npz
  - M11 Zero-Pad  (A00_affix_m11_pad_s{seed}) pada features_affix/features_norm.npz

Seed standar (konsisten dengan eksperimen Kata):
  [42, 7, 123, 2024, 999]

Fitur:
  - Otomatis RESUME: run yang sudah selesai (summary.json + fold_metrics.csv +
    history.csv + predictions.csv) otomatis dilewati (s2024 langsung ter-skip).
  - Aman terhadap exit code teardown CUDA di Windows (cek integritas output).
  - Otomatis menyimpan --save-history, --save-attention, --save-gates.
  - Di akhir otomatis menyusun:
      * results_affix/analysis/ringkasan_5seed_affix.csv
      * results_affix/analysis/agregasi_5seed_affix.json
      * results_affix/analysis/per_class_5seed_affix_dup.csv
      * results_affix/analysis/per_class_5seed_affix_pad.csv

Contoh perintah:
  .\.venv\Scripts\python.exe scripts/run_affix_5seed.py --dry-run
  .\.venv\Scripts\python.exe scripts/run_affix_5seed.py
  .\.venv\Scripts\python.exe scripts/run_affix_5seed.py --methods dup
  .\.venv\Scripts\python.exe scripts/run_affix_5seed.py --summary-only
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import precision_recall_fscore_support

BASE = Path(r"C:\Users\PENS\Documents\nia\skripshy")
FEAT_DIR = BASE / "features_affix"
OUT_ROOT = BASE / "results_affix"
ANALYSIS_DIR = OUT_ROOT / "analysis"
MM_SCRIPT = BASE / "scripts" / "train_multimodal_attention.py"
PY = sys.executable

DEFAULT_SEEDS = [42, 7, 123, 2024, 999]
EST_MENIT_PER_RUN = 3.0

METHOD_SPECS = {
    "dup": {
        "label": "M11 Duplicate (N<30)",
        "prefix": "D01_affix_m11_dup",
        "data": FEAT_DIR / "features_norm_dup.npz",
    },
    "pad": {
        "label": "M11 Zero-Pad (N<30)",
        "prefix": "A00_affix_m11_pad",
        "data": FEAT_DIR / "features_norm.npz",
    },
}

# Hyperparameter identik dengan M11 referensi / D01_m11_dup
COMMON_ARGS = [
    "--meta", str(FEAT_DIR / "meta.json"),
    "--out-dir", str(OUT_ROOT),
    "--lips-mode", "geo",
    "--fusion", "gated",
    "--add-velocity",
    "--add-hand-local",
    "--lips-mod-drop", "0.2",
    "--label-smoothing", "0.05",
    "--epochs", "120",
    "--patience", "15",
    "--batch-size", "32",
    "--lr", "0.001",
    "--weight-decay", "0.0001",
    "--hidden", "128",
    "--lips-hidden", "32",
    "--layers", "2",
    "--dropout", "0.3",
    "--lips-dropout", "0.5",
    "--device", "auto",
    "--save-history",
    "--save-attention",
    "--save-gates",
]


def run_name_for(method: str, seed: int) -> str:
    return f"{METHOD_SPECS[method]['prefix']}_s{seed}"


def sudah_selesai(run_dir: Path) -> bool:
    req = ["summary.json", "fold_metrics.csv", "history.csv", "predictions.csv", "per_class.csv"]
    return all((run_dir / f).exists() for f in req)


def bangun_perintah(method: str, seed: int) -> list[str]:
    spec = METHOD_SPECS[method]
    return [
        PY,
        str(MM_SCRIPT),
        "--data", str(spec["data"]),
        "--run-name", run_name_for(method, seed),
        "--seed", str(seed),
        *COMMON_ARGS,
    ]


def baca_baris_hasil(method: str, seed: int) -> dict | None:
    rname = run_name_for(method, seed)
    rdir = OUT_ROOT / rname
    if not sudah_selesai(rdir):
        return None

    summ = json.loads((rdir / "summary.json").read_text(encoding="utf-8"))
    fm = pd.read_csv(rdir / "fold_metrics.csv")
    fm = fm[fm["subset"] == "semua"].set_index("fold")
    h = pd.read_csv(rdir / "history.csv")

    tr_accs, va_accs, va_f1s, te_accs, vl_bests, ep_bests = [], [], [], [], [], []
    for f in sorted(fm.index):
        g = h[h["fold"] == f].sort_values("epoch")
        is_best = g["is_best"].astype(str).str.lower().isin(["true", "1", "yes"])
        b = g[is_best].iloc[-1] if is_best.any() else g.loc[g["val_f1"].idxmax()]
        tr_accs.append(float(b["train_acc"]) * 100.0 if "train_acc" in g.columns else np.nan)
        va_accs.append(float(b["val_acc"]) * 100.0)
        va_f1s.append(float(b["val_f1"]) * 100.0)
        te_accs.append(float(fm.loc[f, "acc"]) * 100.0)
        vl_bests.append(float(b["val_loss"]))
        ep_bests.append(float(b["epoch"]))

    tr_m = float(np.nanmean(tr_accs))
    va_m = float(np.mean(va_accs))
    va_f1_m = float(np.mean(va_f1s))
    te_m = float(summ["semua"]["acc_mean"]) * 100.0

    return {
        "method": method,
        "label": METHOD_SPECS[method]["label"],
        "seed": seed,
        "run_name": rname,
        "pooled_acc": float(summ["semua"]["pooled"]["acc"]) * 100.0,
        "pooled_f1": float(summ["semua"]["pooled"]["macro_f1"]) * 100.0,
        "fold_acc_mean": te_m,
        "fold_acc_sd": float(summ["semua"]["acc_sd"]) * 100.0,
        "fold_f1_mean": float(summ["semua"]["f1_mean"]) * 100.0,
        "fold_f1_sd": float(summ["semua"]["f1_sd"]) * 100.0,
        "short_pooled_acc": float(summ["N<30"]["pooled"]["acc"]) * 100.0,
        "short_pooled_f1": float(summ["N<30"]["pooled"]["macro_f1"]) * 100.0,
        "long_pooled_acc": float(summ["N>=30"]["pooled"]["acc"]) * 100.0,
        "long_pooled_f1": float(summ["N>=30"]["pooled"]["macro_f1"]) * 100.0,
        "train_acc_best": tr_m,
        "val_acc_best": va_m,
        "val_f1_best": va_f1_m,
        "val_loss_best": float(np.mean(vl_bests)),
        "gap_train_test": tr_m - te_m,
        "gap_val_test": va_m - te_m,
        "best_epoch_mean": float(np.mean(ep_bests)),
    }


def ringkas_per_kelas_5seed(method: str, seeds: list[int]) -> pd.DataFrame | None:
    per_seed_dfs = []
    labels_ref = None
    for s in seeds:
        rdir = OUT_ROOT / run_name_for(method, s)
        if not sudah_selesai(rdir):
            continue
        pr = pd.read_csv(rdir / "predictions.csv")
        labels = pd.read_csv(rdir / "per_class.csv")["kelas"].astype(str).tolist()
        if labels_ref is None:
            labels_ref = labels
        C = len(labels)
        p_arr, r_arr, f_arr, sup = precision_recall_fscore_support(
            pr["y_true"], pr["y_pred"], labels=list(range(C)), zero_division=0
        )
        per_seed_dfs.append(
            pd.DataFrame(
                {
                    "seed": s,
                    "kelas": labels,
                    "n": sup,
                    "precision": p_arr * 100.0,
                    "recall": r_arr * 100.0,
                    "f1": f_arr * 100.0,
                }
            )
        )
    if not per_seed_dfs:
        return None
    cat = pd.concat(per_seed_dfs, ignore_index=True)
    agg = (
        cat.groupby("kelas", sort=False)
        .agg(
            n=("n", "first"),
            n_seeds=("seed", "count"),
            precision_mean=("precision", "mean"),
            precision_sd=("precision", "std"),
            recall_mean=("recall", "mean"),
            recall_sd=("recall", "std"),
            f1_mean=("f1", "mean"),
            f1_sd=("f1", "std"),
        )
        .reset_index()
        .sort_values("f1_mean", ascending=False)
    )
    return agg.round(4)


def buat_ringkasan(methods: list[str], seeds: list[int]) -> None:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for m in methods:
        for s in seeds:
            r = baca_baris_hasil(m, s)
            if r is not None:
                rows.append(r)

    if not rows:
        print("Belum ada hasil run yang selesai.")
        return

    df = pd.DataFrame(rows)
    csv_out = ANALYSIS_DIR / "ringkasan_5seed_affix.csv"
    df.round(4).to_csv(csv_out, index=False)

    print("\n" + "=" * 96)
    print("RINGKASAN VALIDASI 5-SEED AFFIX (18 KELAS IMBUHAN SIBI)")
    print("=" * 96)
    cols_show = [
        "run_name", "pooled_acc", "pooled_f1", "fold_acc_mean", "fold_acc_sd",
        "short_pooled_acc", "long_pooled_acc", "gap_train_test",
    ]
    print(df[cols_show].to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    agregasi: dict = {"seeds_requested": seeds, "methods": {}}
    print("\n--- Agregasi Lintas Seed (Mean ± SD) ---")
    for m in methods:
        sub = df[df["method"] == m].sort_values("seed")
        if sub.empty:
            continue
        best_row = sub.loc[sub["pooled_f1"].idxmax()]
        info = {
            "label": METHOD_SPECS[m]["label"],
            "n_seeds": int(len(sub)),
            "seeds_done": [int(x) for x in sub["seed"].tolist()],
            "pooled_acc_mean": float(sub["pooled_acc"].mean()),
            "pooled_acc_sd": float(sub["pooled_acc"].std(ddof=1)) if len(sub) > 1 else 0.0,
            "pooled_f1_mean": float(sub["pooled_f1"].mean()),
            "pooled_f1_sd": float(sub["pooled_f1"].std(ddof=1)) if len(sub) > 1 else 0.0,
            "fold_acc_mean": float(sub["fold_acc_mean"].mean()),
            "fold_acc_sd": float(sub["fold_acc_mean"].std(ddof=1)) if len(sub) > 1 else 0.0,
            "short_acc_mean": float(sub["short_pooled_acc"].mean()),
            "short_acc_sd": float(sub["short_pooled_acc"].std(ddof=1)) if len(sub) > 1 else 0.0,
            "short_f1_mean": float(sub["short_pooled_f1"].mean()),
            "short_f1_sd": float(sub["short_pooled_f1"].std(ddof=1)) if len(sub) > 1 else 0.0,
            "long_acc_mean": float(sub["long_pooled_acc"].mean()),
            "long_acc_sd": float(sub["long_pooled_acc"].std(ddof=1)) if len(sub) > 1 else 0.0,
            "gap_train_test_mean": float(sub["gap_train_test"].mean()),
            "best_seed": int(best_row["seed"]),
            "best_run_name": str(best_row["run_name"]),
            "best_pooled_acc": float(best_row["pooled_acc"]),
            "best_pooled_f1": float(best_row["pooled_f1"]),
        }
        agregasi["methods"][m] = info
        print(
            f"  {info['label']:<22} (n={info['n_seeds']}) | "
            f"Pooled Acc {info['pooled_acc_mean']:.2f}% ± {info['pooled_acc_sd']:.2f} | "
            f"Macro-F1 {info['pooled_f1_mean']:.2f}% ± {info['pooled_f1_sd']:.2f} | "
            f"N<30 {info['short_acc_mean']:.2f}% | "
            f"Best: s{info['best_seed']} ({info['best_pooled_acc']:.2f}%)"
        )

        pc_agg = ringkas_per_kelas_5seed(m, seeds)
        if pc_agg is not None:
            pc_agg.to_csv(ANALYSIS_DIR / f"per_class_5seed_affix_{m}.csv", index=False)

    # Uji berpasangan Dup vs Pad pada seed yang sama
    if "dup" in agregasi["methods"] and "pad" in agregasi["methods"]:
        d_df = df[df["method"] == "dup"].set_index("seed")
        p_df = df[df["method"] == "pad"].set_index("seed")
        common_seeds = sorted(set(d_df.index) & set(p_df.index))
        if len(common_seeds) >= 2:
            diff_acc = (d_df.loc[common_seeds, "pooled_acc"] - p_df.loc[common_seeds, "pooled_acc"]).to_numpy()
            diff_f1 = (d_df.loc[common_seeds, "pooled_f1"] - p_df.loc[common_seeds, "pooled_f1"]).to_numpy()
            diff_short = (d_df.loc[common_seeds, "short_pooled_acc"] - p_df.loc[common_seeds, "short_pooled_acc"]).to_numpy()
            t_acc, p_acc = stats.ttest_rel(d_df.loc[common_seeds, "pooled_acc"], p_df.loc[common_seeds, "pooled_acc"])
            t_f1, p_f1 = stats.ttest_rel(d_df.loc[common_seeds, "pooled_f1"], p_df.loc[common_seeds, "pooled_f1"])
            agregasi["paired_dup_vs_pad"] = {
                "common_seeds": common_seeds,
                "n_wins_dup_acc": int((diff_acc > 0).sum()),
                "delta_acc_mean": float(diff_acc.mean()),
                "delta_acc_sd": float(diff_acc.std(ddof=1)),
                "delta_f1_mean": float(diff_f1.mean()),
                "delta_f1_sd": float(diff_f1.std(ddof=1)),
                "delta_short_acc_mean": float(diff_short.mean()),
                "ttest_acc_t": float(t_acc),
                "ttest_acc_p": float(p_acc),
                "ttest_f1_t": float(t_f1),
                "ttest_f1_p": float(p_f1),
            }
            print(
                f"\n  Paired Dup − Pad ({len(common_seeds)} seed): "
                f"ΔAcc = {diff_acc.mean():+.2f} ± {diff_acc.std(ddof=1):.2f} pp "
                f"(Dup menang {int((diff_acc > 0).sum())}/{len(common_seeds)}, paired t-test p={p_acc:.4f}) | "
                f"ΔF1 = {diff_f1.mean():+.2f} pp (p={p_f1:.4f}) | "
                f"ΔN<30 = {diff_short.mean():+.2f} pp"
            )

    json_out = ANALYSIS_DIR / "agregasi_5seed_affix.json"
    json_out.write_text(json.dumps(agregasi, indent=2), encoding="utf-8")
    print(f"\nTersimpan:\n  - {csv_out}\n  - {json_out}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Runner Validasi 5-Seed Affix (M11 Duplicate & Zero-Pad).")
    ap.add_argument("--methods", nargs="+", choices=["dup", "pad"], default=["dup", "pad"])
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument("--dry-run", action="store_true", help="Tampilkan daftar run tanpa mengeksekusi.")
    ap.add_argument("--summary-only", action="store_true", help="Hanya hitung ringkasan dari hasil yang sudah ada.")
    args = ap.parse_args()

    if args.summary_only:
        buat_ringkasan(args.methods, args.seeds)
        return

    queue: list[tuple[str, int]] = []
    skipped: list[str] = []
    for m in args.methods:
        for s in args.seeds:
            rname = run_name_for(m, s)
            if sudah_selesai(OUT_ROOT / rname):
                skipped.append(rname)
            else:
                queue.append((m, s))

    print(f"Metode : {args.methods} | Seeds: {args.seeds}")
    print(f"Sudah selesai (skip): {len(skipped)} -> {skipped}")
    print(f"Akan dijalankan     : {len(queue)} run (~{len(queue) * EST_MENIT_PER_RUN:.0f} menit di GPU)")
    for idx, (m, s) in enumerate(queue, 1):
        print(f"  [{idx}/{len(queue)}] {run_name_for(m, s)} ({METHOD_SPECS[m]['label']})")

    if args.dry_run:
        print("\n[DRY-RUN] Tidak ada training yang dijalankan.")
        buat_ringkasan(args.methods, args.seeds)
        return

    t_all = time.time()
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    for idx, (m, s) in enumerate(queue, 1):
        rname = run_name_for(m, s)
        rdir = OUT_ROOT / rname
        print("\n" + "#" * 88)
        print(f"# [{idx}/{len(queue)}] Menjalankan {rname} ({METHOD_SPECS[m]['label']}, seed={s})")
        print("#" * 88)
        t0 = time.time()
        cmd = bangun_perintah(m, s)
        proc = subprocess.run(cmd, env=env)
        dur = (time.time() - t0) / 60.0
        if sudah_selesai(rdir):
            note = "" if proc.returncode == 0 else f" (catatan: exit code teardown={proc.returncode}, output lengkap)"
            print(f"[OK] {rname} selesai dalam {dur:.1f} menit{note}")
        else:
            print(f"[GAGAL] {rname} tidak menghasilkan output lengkap (exit={proc.returncode})")
            sys.exit(1)

    print(f"\nSeluruh antrean selesai dalam {(time.time() - t_all) / 60.0:.1f} menit.")
    buat_ringkasan(args.methods, args.seeds)


if __name__ == "__main__":
    main()
