r"""
Validasi 5-Seed untuk Kategori SIBI (Alphabet 26 Kelas / Number 41 Kelas):
  - M11 Duplicate (D01_<cat>_m11_dup_s{seed}) pada features_<cat>/features_norm_dup.npz
  - M11 Zero-Pad  (A00_<cat>_m11_pad_s{seed}) pada features_<cat>/features_norm.npz

Seed standar (konsisten dengan Kata & Affix): [42, 7, 123, 2024, 999]

Fitur:
  - Otomatis RESUME (run yang sudah selesai dilewati).
  - Aman terhadap exit code teardown CUDA di Windows (cek integritas output).
  - Otomatis menyimpan --save-history, --save-attention, --save-gates.
  - Otomatis menyusun ringkasan 5-seed, paired t-test Dup vs Pad, one-sample t-test vs
    benchmark Patricia Ho & Handri Santoso (JAIC 2025), dan per-kelas 5-seed di:
      results_<cat>/analysis/

Contoh perintah:
  .\.venv\Scripts\python.exe scripts/run_category_5seed.py --category alphabet --dry-run
  .\.venv\Scripts\python.exe scripts/run_category_5seed.py --category alphabet --seeds 2024
  .\.venv\Scripts\python.exe scripts/run_category_5seed.py --category alphabet
  .\.venv\Scripts\python.exe scripts/run_category_5seed.py --category number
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
MM_SCRIPT = BASE / "scripts" / "train_multimodal_attention.py"
PY = sys.executable

DEFAULT_SEEDS = [42, 7, 123, 2024, 999]
EST_MENIT_PER_RUN = 2.5

BENCHMARKS = {
    "alphabet": {"ho_2025": 93.94, "title": "Alphabet SIBI (26 Kelas)"},
    "number": {"ho_2025": 91.48, "title": "Number SIBI (41 Kelas)"},
    "affix": {"ho_2025": 68.17, "title": "Affix SIBI (18 Kelas)"},
}


def build_specs(cat: str) -> tuple[Path, Path, Path, dict]:
    feat_dir = BASE / f"features_{cat}"
    out_root = BASE / f"results_{cat}"
    analysis_dir = out_root / "analysis"
    specs = {
        "dup": {
            "label": "M11 Duplicate (N<30)",
            "prefix": f"D01_{cat}_m11_dup",
            "data": feat_dir / "features_norm_dup.npz",
        },
        "pad": {
            "label": "M11 Zero-Pad (N<30)",
            "prefix": f"A00_{cat}_m11_pad",
            "data": feat_dir / "features_norm.npz",
        },
    }
    return feat_dir, out_root, analysis_dir, specs


def run_name_for(specs: dict, method: str, seed: int) -> str:
    return f"{specs[method]['prefix']}_s{seed}"


def sudah_selesai(run_dir: Path) -> bool:
    req = ["summary.json", "fold_metrics.csv", "history.csv", "predictions.csv", "per_class.csv"]
    return all((run_dir / f).exists() for f in req)


def bangun_perintah(feat_dir: Path, out_root: Path, specs: dict, method: str, seed: int) -> list[str]:
    return [
        PY,
        str(MM_SCRIPT),
        "--data", str(specs[method]["data"]),
        "--meta", str(feat_dir / "meta.json"),
        "--out-dir", str(out_root),
        "--run-name", run_name_for(specs, method, seed),
        "--seed", str(seed),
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


def baca_baris_hasil(out_root: Path, specs: dict, method: str, seed: int) -> dict | None:
    rname = run_name_for(specs, method, seed)
    rdir = out_root / rname
    if not sudah_selesai(rdir):
        return None

    summ = json.loads((rdir / "summary.json").read_text(encoding="utf-8"))
    fm = pd.read_csv(rdir / "fold_metrics.csv")
    fm = fm[fm["subset"] == "semua"].set_index("fold")
    h = pd.read_csv(rdir / "history.csv")

    tr_accs, va_accs, va_f1s, vl_bests, ep_bests = [], [], [], [], []
    for f in sorted(fm.index):
        g = h[h["fold"] == f].sort_values("epoch")
        is_best = g["is_best"].astype(str).str.lower().isin(["true", "1", "yes"])
        b = g[is_best].iloc[-1] if is_best.any() else g.loc[g["val_f1"].idxmax()]
        tr_accs.append(float(b["train_acc"]) * 100.0 if "train_acc" in g.columns else np.nan)
        va_accs.append(float(b["val_acc"]) * 100.0)
        va_f1s.append(float(b["val_f1"]) * 100.0)
        vl_bests.append(float(b["val_loss"]))
        ep_bests.append(float(b["epoch"]))

    tr_m = float(np.nanmean(tr_accs))
    va_m = float(np.mean(va_accs))
    te_m = float(summ["semua"]["acc_mean"]) * 100.0

    return {
        "method": method,
        "label": specs[method]["label"],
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
        "val_f1_best": float(np.mean(va_f1s)),
        "val_loss_best": float(np.mean(vl_bests)),
        "gap_train_test": tr_m - te_m,
        "gap_val_test": va_m - te_m,
        "best_epoch_mean": float(np.mean(ep_bests)),
    }


def ringkas_per_kelas(out_root: Path, specs: dict, method: str, seeds: list[int]) -> pd.DataFrame | None:
    dfs = []
    for s in seeds:
        rdir = out_root / run_name_for(specs, method, s)
        if not sudah_selesai(rdir):
            continue
        pr = pd.read_csv(rdir / "predictions.csv")
        labels = pd.read_csv(rdir / "per_class.csv")["kelas"].astype(str).tolist()
        C = len(labels)
        p_arr, r_arr, f_arr, sup = precision_recall_fscore_support(
            pr["y_true"], pr["y_pred"], labels=list(range(C)), zero_division=0
        )
        dfs.append(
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
    if not dfs:
        return None
    cat_df = pd.concat(dfs, ignore_index=True)
    return (
        cat_df.groupby("kelas", sort=False)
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
        .round(4)
    )


def buat_ringkasan(cat: str, out_root: Path, analysis_dir: Path, specs: dict, methods: list[str], seeds: list[int]) -> None:
    analysis_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for m in methods:
        for s in seeds:
            r = baca_baris_hasil(out_root, specs, m, s)
            if r is not None:
                rows.append(r)

    if not rows:
        print(f"Belum ada hasil run {cat} yang selesai.")
        return

    df = pd.DataFrame(rows)
    csv_out = analysis_dir / f"ringkasan_5seed_{cat}.csv"
    df.round(4).to_csv(csv_out, index=False)

    bm = BENCHMARKS[cat]
    print("\n" + "=" * 98)
    print(f"RINGKASAN VALIDASI 5-SEED {bm['title'].upper()}")
    print("=" * 98)
    cols = [
        "run_name", "pooled_acc", "pooled_f1", "fold_acc_mean", "fold_acc_sd",
        "short_pooled_acc", "long_pooled_acc", "gap_train_test",
    ]
    print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    agregasi: dict = {"category": cat, "benchmark_ho_2025": bm["ho_2025"], "seeds_requested": seeds, "methods": {}}
    print("\n--- Agregasi Lintas Seed (Mean ± SD) ---")
    for m in methods:
        sub = df[df["method"] == m].sort_values("seed")
        if sub.empty:
            continue
        best_row = sub.loc[sub["pooled_f1"].idxmax()]
        accs = sub["pooled_acc"].to_numpy()
        vs_bm = {}
        if len(accs) >= 2:
            t_b, p_b = stats.ttest_1samp(accs, bm["ho_2025"])
            vs_bm = {"delta": float(accs.mean() - bm["ho_2025"]), "t": float(t_b), "p": float(p_b)}
        info = {
            "label": specs[m]["label"],
            "n_seeds": int(len(sub)),
            "seeds_done": [int(x) for x in sub["seed"].tolist()],
            "pooled_acc_mean": float(accs.mean()),
            "pooled_acc_sd": float(accs.std(ddof=1)) if len(sub) > 1 else 0.0,
            "pooled_f1_mean": float(sub["pooled_f1"].mean()),
            "pooled_f1_sd": float(sub["pooled_f1"].std(ddof=1)) if len(sub) > 1 else 0.0,
            "fold_acc_mean": float(sub["fold_acc_mean"].mean()),
            "fold_acc_sd": float(sub["fold_acc_mean"].std(ddof=1)) if len(sub) > 1 else 0.0,
            "short_acc_mean": float(sub["short_pooled_acc"].mean()),
            "short_acc_sd": float(sub["short_pooled_acc"].std(ddof=1)) if len(sub) > 1 else 0.0,
            "long_acc_mean": float(sub["long_pooled_acc"].mean()),
            "long_acc_sd": float(sub["long_pooled_acc"].std(ddof=1)) if len(sub) > 1 else 0.0,
            "gap_train_test_mean": float(sub["gap_train_test"].mean()),
            "best_seed": int(best_row["seed"]),
            "best_run_name": str(best_row["run_name"]),
            "best_pooled_acc": float(best_row["pooled_acc"]),
            "best_pooled_f1": float(best_row["pooled_f1"]),
            "vs_ho_2025": vs_bm,
        }
        agregasi["methods"][m] = info
        print(
            f"  {info['label']:<22} (n={info['n_seeds']}) | "
            f"Pooled Acc {info['pooled_acc_mean']:.2f}% ± {info['pooled_acc_sd']:.2f} | "
            f"Macro-F1 {info['pooled_f1_mean']:.2f}% ± {info['pooled_f1_sd']:.2f} | "
            f"N<30 {info['short_acc_mean']:.2f}% | "
            f"Best: s{info['best_seed']} ({info['best_pooled_acc']:.2f}%)"
        )
        pc_agg = ringkas_per_kelas(out_root, specs, m, seeds)
        if pc_agg is not None:
            pc_agg.to_csv(analysis_dir / f"per_class_5seed_{cat}_{m}.csv", index=False)

    if "dup" in agregasi["methods"] and "pad" in agregasi["methods"]:
        d_df = df[df["method"] == "dup"].set_index("seed")
        p_df = df[df["method"] == "pad"].set_index("seed")
        common = sorted(set(d_df.index) & set(p_df.index))
        if len(common) >= 2:
            diff_acc = (d_df.loc[common, "pooled_acc"] - p_df.loc[common, "pooled_acc"]).to_numpy()
            diff_f1 = (d_df.loc[common, "pooled_f1"] - p_df.loc[common, "pooled_f1"]).to_numpy()
            t_acc, p_acc = stats.ttest_rel(d_df.loc[common, "pooled_acc"], p_df.loc[common, "pooled_acc"])
            t_f1, p_f1 = stats.ttest_rel(d_df.loc[common, "pooled_f1"], p_df.loc[common, "pooled_f1"])
            agregasi["paired_dup_vs_pad"] = {
                "common_seeds": common,
                "n_wins_dup_acc": int((diff_acc > 0).sum()),
                "delta_acc_mean": float(diff_acc.mean()),
                "delta_acc_sd": float(diff_acc.std(ddof=1)),
                "delta_f1_mean": float(diff_f1.mean()),
                "ttest_acc_p": float(p_acc),
                "ttest_f1_p": float(p_f1),
            }
            print(
                f"\n  Paired Dup − Pad ({len(common)} seed): "
                f"ΔAcc = {diff_acc.mean():+.2f} ± {diff_acc.std(ddof=1):.2f} pp "
                f"(Dup menang {int((diff_acc > 0).sum())}/{len(common)}, p={p_acc:.4f}) | "
                f"ΔF1 = {diff_f1.mean():+.2f} pp (p={p_f1:.4f})"
            )

    json_out = analysis_dir / f"agregasi_5seed_{cat}.json"
    json_out.write_text(json.dumps(agregasi, indent=2), encoding="utf-8")
    print(f"\nTersimpan:\n  - {csv_out}\n  - {json_out}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Runner Validasi 5-Seed untuk Alphabet / Number SIBI.")
    ap.add_argument("--category", required=True, choices=["alphabet", "number", "affix"])
    ap.add_argument("--methods", nargs="+", choices=["dup", "pad"], default=["dup", "pad"])
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()

    feat_dir, out_root, analysis_dir, specs = build_specs(args.category)

    if args.summary_only:
        buat_ringkasan(args.category, out_root, analysis_dir, specs, args.methods, args.seeds)
        return

    for m in args.methods:
        if not specs[m]["data"].exists() and not args.dry_run:
            raise SystemExit(
                f"File fitur belum ada: {specs[m]['data']}\n"
                f"Jalankan Tahap 3 (preprocess_features.py & make_short_variants.py) terlebih dahulu!"
            )

    queue, skipped = [], []
    for m in args.methods:
        for s in args.seeds:
            rn = run_name_for(specs, m, s)
            if sudah_selesai(out_root / rn):
                skipped.append(rn)
            else:
                queue.append((m, s))

    print(f"Kategori: {args.category.upper()} | Metode: {args.methods} | Seeds: {args.seeds}")
    print(f"Sudah selesai (skip): {len(skipped)} -> {skipped}")
    print(f"Akan dijalankan     : {len(queue)} run (~{len(queue) * EST_MENIT_PER_RUN:.0f} menit di GPU)")
    for idx, (m, s) in enumerate(queue, 1):
        print(f"  [{idx}/{len(queue)}] {run_name_for(specs, m, s)} ({specs[m]['label']})")

    if args.dry_run:
        print("\n[DRY-RUN] Tidak ada training yang dijalankan.")
        buat_ringkasan(args.category, out_root, analysis_dir, specs, args.methods, args.seeds)
        return

    out_root.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    for idx, (m, s) in enumerate(queue, 1):
        rn = run_name_for(specs, m, s)
        rdir = out_root / rn
        print("\n" + "#" * 88)
        print(f"# [{idx}/{len(queue)}] {rn} ({specs[m]['label']}, seed={s})")
        print("#" * 88)
        t0 = time.time()
        proc = subprocess.run(bangun_perintah(feat_dir, out_root, specs, m, s), env=env)
        dur = (time.time() - t0) / 60.0
        if sudah_selesai(rdir):
            note = "" if proc.returncode == 0 else f" (catatan: exit teardown={proc.returncode}, output lengkap)"
            print(f"[OK] {rn} selesai dalam {dur:.1f} menit{note}")
        else:
            print(f"[GAGAL] {rn} tidak menghasilkan output lengkap (exit={proc.returncode})")
            sys.exit(1)

    print(f"\nSeluruh antrean {args.category.upper()} selesai dalam {(time.time() - t_all) / 60.0:.1f} menit.")
    buat_ringkasan(args.category, out_root, analysis_dir, specs, args.methods, args.seeds)


if __name__ == "__main__":
    main()
