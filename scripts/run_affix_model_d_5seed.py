r"""
Validasi 5-Seed + Uji Statistik Lengkap untuk Affix Model D (ANG+R15):
  D01_affix_ang_rot15_s{42, 7, 123, 2024, 999}
  (M11 Duplicate N<30 + 68 fitur HandAngles 3D + Augmentasi Rotasi 3D ±15°)

Dibandingkan secara berpasangan pada 5 seed & 5 fold IDENTIK terhadap:
  - Baseline Dup : D01_affix_m11_dup_s{7, 42, 123, 999, 2024}
  - Baseline Pad : A00_affix_m11_pad_s{7, 42, 123, 999, 2024}
  - Benchmark    : Ho & Santoso (2025) = 68.17% & Ho & Santoso (2026) = 81.17%

Fitur:
  - Otomatis RESUME (seed 999 yang sudah selesai dilewati).
  - Aman terhadap exit code teardown CUDA di Windows (verifikasi 5 berkas wajib).
  - Uji statistik lengkap:
      1. Global 5-seed (Mean ± SD, 95% t-CI, Shapiro-Wilk, paired t-test, Wilcoxon,
         Cohen's d, Levene variance test, one-sample t-test vs Ho 2025 & Ho 2026).
      2. Paired 25 fold-run (5 seed x 5 fold) + Bootstrap 95% CI (5.000 resample).
      3. Uji McNemar tingkat sampel (N=3.946) per seed & 5-seed Majority-Vote Ensemble.
      4. Paired 22 Signer + Bootstrap 95% CI per Signer (5.000 resample), termasuk Fold 3.
      5. Analisis 18 Kelas & Pasangan Konfusi 5-seed (19.730 prediksi):
         man<->pun, me<->se, me<->ter, di<->ke, ke<->ter, pe<->se, ke<->pe, ti<->wati.
      6. Overfitting & Generalization Gap 5-seed (Train/Val/Test, Val Loss, ECE).

Keluaran: results_affix/analysis/model_d_5seed/*.{csv,json}

Contoh perintah:
  .\.venv\Scripts\python.exe scripts/run_affix_model_d_5seed.py --dry-run
  .\.venv\Scripts\python.exe scripts/run_affix_model_d_5seed.py
  .\.venv\Scripts\python.exe scripts/run_affix_model_d_5seed.py --summary-only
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
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

BASE = Path(r"C:\Users\PENS\Documents\nia\skripshy")
FEAT_DIR = BASE / "features_affix"
RES_DIR = BASE / "results_affix"
OUT_DIR = RES_DIR / "analysis" / "model_d_5seed"
MM_SCRIPT = BASE / "scripts" / "train_multimodal_attention.py"
PY = sys.executable

DEFAULT_SEEDS = [42, 7, 123, 2024, 999]
MOD_D_PREFIX = "D01_affix_ang_rot15"
BASE_DUP_PREFIX = "D01_affix_m11_dup"
BASE_PAD_PREFIX = "A00_affix_m11_pad"
HO_2025 = 68.17
HO_2026 = 81.17
EST_MENIT_PER_RUN = 2.5


def sudah_selesai(run_dir: Path) -> bool:
    req = ["summary.json", "fold_metrics.csv", "history.csv", "predictions.csv", "per_class.csv"]
    return all((run_dir / f).exists() for f in req)


def bangun_perintah(seed: int) -> list[str]:
    return [
        PY,
        str(MM_SCRIPT),
        "--data", str(FEAT_DIR / "features_norm_dup.npz"),
        "--meta", str(FEAT_DIR / "meta.json"),
        "--out-dir", str(RES_DIR),
        "--run-name", f"{MOD_D_PREFIX}_s{seed}",
        "--seed", str(seed),
        "--lips-mode", "geo",
        "--fusion", "gated",
        "--add-velocity",
        "--add-hand-local",
        "--add-hand-angles",
        "--rot-aug-deg", "15",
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


def ci95_t(vals: np.ndarray) -> tuple[float, float]:
    vals = np.asarray(vals, float)
    m = vals.mean()
    if len(vals) < 2:
        return float(m), float(m)
    se = vals.std(ddof=1) / np.sqrt(len(vals))
    tcrit = stats.t.ppf(0.975, df=len(vals) - 1)
    return float(m - tcrit * se), float(m + tcrit * se)


def bootstrap_ci(vals: np.ndarray, n_boot: int = 5000, seed: int = 0) -> tuple[float, float]:
    vals = np.asarray(vals, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    boots = vals[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi)


def cohens_d_paired(a: np.ndarray, b: np.ndarray) -> float:
    diff = np.asarray(a, float) - np.asarray(b, float)
    sd = diff.std(ddof=1)
    return float(diff.mean() / sd) if sd > 1e-12 else 0.0


def shapiro_safe(vals: np.ndarray) -> dict:
    vals = np.asarray(vals, float)
    vals = vals[~np.isnan(vals)]
    if len(vals) < 3 or np.std(vals) < 1e-12:
        return {"W": np.nan, "p": np.nan}
    w, p = stats.shapiro(vals)
    return {"W": float(w), "p": float(p)}


def mcnemar_exact(ok_a: np.ndarray, ok_b: np.ndarray) -> dict:
    ok_a = np.asarray(ok_a, bool)
    ok_b = np.asarray(ok_b, bool)
    a_win = int((ok_a & ~ok_b).sum())
    b_win = int((~ok_a & ok_b).sum())
    n_disc = a_win + b_win
    if n_disc == 0:
        return {"a_win": 0, "b_win": 0, "n_disc": 0, "chi2_cc": 0.0, "p_exact": 1.0}
    chi2_cc = ((abs(a_win - b_win) - 1) ** 2) / n_disc if abs(a_win - b_win) >= 1 else 0.0
    p_exact = float(stats.binomtest(min(a_win, b_win), n_disc, 0.5, alternative="two-sided").pvalue)
    return {"a_win": a_win, "b_win": b_win, "n_disc": n_disc, "chi2_cc": float(chi2_cc), "p_exact": p_exact}


def calc_ece(conf: np.ndarray, ok: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(conf)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (conf >= lo) & (conf <= hi if i == n_bins - 1 else conf < hi)
        if m.any():
            ece += (m.sum() / n) * abs(ok[m].mean() - conf[m].mean())
    return float(ece)


def baca_ringkas_run(prefix: str, seed: int) -> dict | None:
    rname = f"{prefix}_s{seed}"
    rdir = RES_DIR / rname
    if not sudah_selesai(rdir):
        return None
    summ = json.loads((rdir / "summary.json").read_text(encoding="utf-8"))
    h = pd.read_csv(rdir / "history.csv")
    pr = pd.read_csv(rdir / "predictions.csv")

    tr_accs, va_accs, tr_l, va_l, eps = [], [], [], [], []
    for f in range(5):
        g = h[h["fold"] == f].sort_values("epoch")
        ib = g["is_best"].astype(str).str.lower().isin(["true", "1", "yes"])
        b = g[ib].iloc[-1] if ib.any() else g.loc[g["val_f1"].idxmax()]
        tr_accs.append(float(b["train_acc"]) * 100.0)
        va_accs.append(float(b["val_acc"]) * 100.0)
        tr_l.append(float(b["train_loss_raw"] if "train_loss_raw" in b else b["train_loss"]))
        va_l.append(float(b["val_loss"]))
        eps.append(float(b["epoch"]))

    tr_m = float(np.mean(tr_accs))
    va_m = float(np.mean(va_accs))
    te_m = float(summ["semua"]["acc_mean"]) * 100.0
    ok = (pr["y_true"] == pr["y_pred"]).to_numpy()
    ece = calc_ece(pr["conf"].to_numpy(), ok)

    return {
        "prefix": prefix,
        "seed": seed,
        "run_name": rname,
        "pooled_acc": float(summ["semua"]["pooled"]["acc"]) * 100.0,
        "pooled_f1": float(summ["semua"]["pooled"]["macro_f1"]) * 100.0,
        "fold_acc_mean": te_m,
        "fold_acc_sd": float(summ["semua"]["acc_sd"]) * 100.0,
        "short_acc": float(summ["N<30"]["pooled"]["acc"]) * 100.0,
        "long_acc": float(summ["N>=30"]["pooled"]["acc"]) * 100.0,
        "train_acc": tr_m,
        "val_acc": va_m,
        "gap_train_val": tr_m - va_m,
        "gap_train_test": tr_m - te_m,
        "gap_val_test": va_m - te_m,
        "train_loss": float(np.mean(tr_l)),
        "val_loss": float(np.mean(va_l)),
        "best_epoch": float(np.mean(eps)),
        "ece": ece,
    }


def load_preds(prefix: str, seeds: list[int]) -> dict[int, pd.DataFrame]:
    out = {}
    for s in seeds:
        p = RES_DIR / f"{prefix}_s{s}" / "predictions.csv"
        if p.exists():
            out[s] = pd.read_csv(p).sort_values("file").reset_index(drop=True)
    return out


def majority_vote(pdict: dict[int, pd.DataFrame], seeds: list[int], n_classes: int) -> np.ndarray:
    N = len(pdict[seeds[0]])
    votes = np.zeros((N, n_classes), dtype=np.float64)
    for s in seeds:
        yp = pdict[s]["y_pred"].to_numpy()
        cf = pdict[s]["conf"].to_numpy()
        votes[np.arange(N), yp] += 1.0 + 1e-3 * cf
    return votes.argmax(axis=1)


def jalankan_analisis(seeds: list[int]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seeds_sorted = sorted(seeds)

    rows_d = [r for s in seeds_sorted if (r := baca_ringkas_run(MOD_D_PREFIX, s)) is not None]
    rows_b = [r for s in seeds_sorted if (r := baca_ringkas_run(BASE_DUP_PREFIX, s)) is not None]
    rows_p = [r for s in seeds_sorted if (r := baca_ringkas_run(BASE_PAD_PREFIX, s)) is not None]

    if not rows_d:
        print("Belum ada run Affix Model D yang selesai.")
        return

    df_d = pd.DataFrame(rows_d).sort_values("seed").reset_index(drop=True)
    df_b = pd.DataFrame(rows_b).sort_values("seed").reset_index(drop=True)
    df_p = pd.DataFrame(rows_p).sort_values("seed").reset_index(drop=True)

    df_all = pd.concat([
        df_d.assign(model="Affix Model D (ANG+R15)"),
        df_b.assign(model="Baseline Dup (D01)"),
        df_p.assign(model="Baseline Pad (A00)"),
    ], ignore_index=True)
    df_all.round(4).to_csv(OUT_DIR / "ringkasan_5seed_affix_model_d_vs_baseline.csv", index=False)

    done_seeds = sorted(set(df_d["seed"]) & set(df_b["seed"]))
    if len(done_seeds) < 2:
        print(f"Baru {len(done_seeds)} seed selesai ({done_seeds}). Ringkasan parsial:")
        print(df_d[["run_name", "pooled_acc", "pooled_f1", "short_acc", "long_acc", "gap_train_test", "val_loss"]].to_string(index=False, float_format=lambda x: f"{x:.2f}"))
        return

    d_preds = load_preds(MOD_D_PREFIX, done_seeds)
    b_preds = load_preds(BASE_DUP_PREFIX, done_seeds)
    p_preds = load_preds(BASE_PAD_PREFIX, done_seeds)
    ref_files = d_preds[done_seeds[0]]["file"].tolist()
    for s in done_seeds:
        assert d_preds[s]["file"].tolist() == ref_files
        assert b_preds[s]["file"].tolist() == ref_files
        assert p_preds[s]["file"].tolist() == ref_files

    labels = pd.read_csv(RES_DIR / f"{MOD_D_PREFIX}_s{done_seeds[0]}" / "per_class.csv")["kelas"].astype(str).tolist()
    C = len(labels)
    N = len(ref_files)
    y_true = d_preds[done_seeds[0]]["y_true"].to_numpy()

    d_sub = df_d[df_d["seed"].isin(done_seeds)].sort_values("seed")
    b_sub = df_b[df_b["seed"].isin(done_seeds)].sort_values("seed")
    p_sub = df_p[df_p["seed"].isin(done_seeds)].sort_values("seed")

    d_acc, b_acc, p_acc = d_sub["pooled_acc"].to_numpy(), b_sub["pooled_acc"].to_numpy(), p_sub["pooled_acc"].to_numpy()
    d_f1, b_f1 = d_sub["pooled_f1"].to_numpy(), b_sub["pooled_f1"].to_numpy()
    d_sh, b_sh = d_sub["short_acc"].to_numpy(), b_sub["short_acc"].to_numpy()
    d_lg, b_lg = d_sub["long_acc"].to_numpy(), b_sub["long_acc"].to_numpy()

    # 1. Global 5-seed & vs Ho 2025 / Ho 2026
    t_ho25, p_ho25 = stats.ttest_1samp(d_acc, HO_2025)
    t_ho26, p_ho26 = stats.ttest_1samp(d_acc, HO_2026)
    t_5_db, p_5_db = stats.ttest_rel(d_acc, b_acc)
    w_5_db = float(stats.wilcoxon(d_acc, b_acc).pvalue)
    t_5_dp, p_5_dp = stats.ttest_rel(d_acc, p_acc)
    w_5_dp = float(stats.wilcoxon(d_acc, p_acc).pvalue)
    lev_stat, lev_p = stats.levene(d_acc, b_acc)

    # 2. Paired 25-fold
    fold_pairs = []
    for s in done_seeds:
        fd = pd.read_csv(RES_DIR / f"{MOD_D_PREFIX}_s{s}" / "fold_metrics.csv")
        fb = pd.read_csv(RES_DIR / f"{BASE_DUP_PREFIX}_s{s}" / "fold_metrics.csv")
        fd = fd[fd["subset"] == "semua"].set_index("fold")
        fb = fb[fb["subset"] == "semua"].set_index("fold")
        for f in range(5):
            fold_pairs.append({
                "seed": s, "fold": f,
                "model_d_acc": float(fd.loc[f, "acc"]) * 100.0,
                "base_dup_acc": float(fb.loc[f, "acc"]) * 100.0,
                "delta_acc": (float(fd.loc[f, "acc"]) - float(fb.loc[f, "acc"])) * 100.0,
                "model_d_f1": float(fd.loc[f, "macro_f1"]) * 100.0,
                "base_dup_f1": float(fb.loc[f, "macro_f1"]) * 100.0,
                "delta_f1": (float(fd.loc[f, "macro_f1"]) - float(fb.loc[f, "macro_f1"])) * 100.0,
            })
    fp_df = pd.DataFrame(fold_pairs)
    fp_df.round(4).to_csv(OUT_DIR / "paired_25fold_affix_model_d_vs_base.csv", index=False)
    t25, p25 = stats.ttest_rel(fp_df["model_d_acc"], fp_df["base_dup_acc"])
    pw25 = float(stats.wilcoxon(fp_df["model_d_acc"], fp_df["base_dup_acc"]).pvalue)

    # 3. McNemar per seed + 5-seed Majority Vote Ensemble
    mc_rows = []
    for s in done_seeds:
        ok_d = (d_preds[s]["y_true"] == d_preds[s]["y_pred"]).to_numpy()
        ok_b = (b_preds[s]["y_true"] == b_preds[s]["y_pred"]).to_numpy()
        mc_rows.append({"scope": f"seed_{s}", "model_d_acc": ok_d.mean() * 100, "base_dup_acc": ok_b.mean() * 100, **mcnemar_exact(ok_d, ok_b)})

    mv_d = majority_vote(d_preds, done_seeds, C)
    mv_b = majority_vote(b_preds, done_seeds, C)
    mv_p = majority_vote(p_preds, done_seeds, C)
    mc_mv_db = mcnemar_exact(mv_d == y_true, mv_b == y_true)
    mc_mv_dp = mcnemar_exact(mv_d == y_true, mv_p == y_true)
    mc_rows.append({"scope": f"{len(done_seeds)}seed_majority_vote", "model_d_acc": (mv_d == y_true).mean() * 100, "base_dup_acc": (mv_b == y_true).mean() * 100, **mc_mv_db})
    mc_df = pd.DataFrame(mc_rows)
    mc_df.to_csv(OUT_DIR / "mcnemar_affix_model_d_vs_base.csv", index=False)

    bm26_mv_p = float(stats.binomtest(int((mv_d == y_true).sum()), N, HO_2026 / 100.0, alternative="two-sided").pvalue)

    # 4. Paired 22 Signer + Bootstrap 95% CI per Signer
    base_meta = d_preds[done_seeds[0]][["file", "y_true", "n_frames", "subject", "fold"]].copy()
    signer_rows = []
    for sub in sorted(base_meta["subject"].unique()):
        m = (base_meta["subject"] == sub).to_numpy()
        d_s = [float((d_preds[s]["y_true"][m] == d_preds[s]["y_pred"][m]).mean() * 100) for s in done_seeds]
        b_s = [float((b_preds[s]["y_true"][m] == b_preds[s]["y_pred"][m]).mean() * 100) for s in done_seeds]
        p_s = [float((p_preds[s]["y_true"][m] == p_preds[s]["y_pred"][m]).mean() * 100) for s in done_seeds]
        ok_d_sub = np.concatenate([(d_preds[s]["y_true"][m] == d_preds[s]["y_pred"][m]).to_numpy() for s in done_seeds]).astype(float) * 100.0
        lo_s, hi_s = bootstrap_ci(ok_d_sub, n_boot=2000, seed=int(sub))
        signer_rows.append({
            "signer": int(sub),
            "fold": int(base_meta.loc[m, "fold"].iloc[0]),
            "n_video": int(m.sum()),
            "model_d_acc": float(np.mean(d_s)),
            "model_d_sd": float(np.std(d_s, ddof=1)),
            "model_d_boot_lo": lo_s,
            "model_d_boot_hi": hi_s,
            "base_dup_acc": float(np.mean(b_s)),
            "base_pad_acc": float(np.mean(p_s)),
            "delta_vs_dup": float(np.mean(d_s) - np.mean(b_s)),
            "delta_vs_pad": float(np.mean(d_s) - np.mean(p_s)),
        })
    sdf = pd.DataFrame(signer_rows)
    sdf.round(3).to_csv(OUT_DIR / "per_signer_22_affix_model_d_vs_base.csv", index=False)

    t_sig, p_sig = stats.ttest_rel(sdf["model_d_acc"], sdf["base_dup_acc"])
    pw_sig = float(stats.wilcoxon(sdf["model_d_acc"], sdf["base_dup_acc"]).pvalue)
    sig_boot_ci = bootstrap_ci(sdf["delta_vs_dup"].to_numpy(), n_boot=5000, seed=42)
    sig_d_boot_ci = bootstrap_ci(sdf["model_d_acc"].to_numpy(), n_boot=5000, seed=42)

    # 5. Per-Class 18 imbuhan & Confusion Pairs (agregat 5-seed)
    cm_d = np.zeros((C, C), dtype=np.int64)
    cm_b = np.zeros((C, C), dtype=np.int64)
    cls_f1_d = {c: [] for c in range(C)}
    cls_f1_b = {c: [] for c in range(C)}
    for s in done_seeds:
        cm_d += confusion_matrix(d_preds[s]["y_true"], d_preds[s]["y_pred"], labels=list(range(C)))
        cm_b += confusion_matrix(b_preds[s]["y_true"], b_preds[s]["y_pred"], labels=list(range(C)))
        _, _, fd_arr, _ = precision_recall_fscore_support(d_preds[s]["y_true"], d_preds[s]["y_pred"], labels=list(range(C)), zero_division=0)
        _, _, fb_arr, _ = precision_recall_fscore_support(b_preds[s]["y_true"], b_preds[s]["y_pred"], labels=list(range(C)), zero_division=0)
        for c in range(C):
            cls_f1_d[c].append(float(fd_arr[c] * 100.0))
            cls_f1_b[c].append(float(fb_arr[c] * 100.0))

    cls_rows = []
    for c in range(C):
        da, ba = np.array(cls_f1_d[c]), np.array(cls_f1_b[c])
        _, pc_p = stats.ttest_rel(da, ba)
        cls_rows.append({
            "kelas": labels[c],
            "model_d_f1": float(da.mean()), "model_d_sd": float(da.std(ddof=1)),
            "base_dup_f1": float(ba.mean()), "base_dup_sd": float(ba.std(ddof=1)),
            "delta_f1": float((da - ba).mean()),
            "ttest_p": float(pc_p),
        })
    cdf = pd.DataFrame(cls_rows).sort_values("delta_f1", ascending=False).reset_index(drop=True)
    cdf.round(3).to_csv(OUT_DIR / "per_class_18_affix_model_d_vs_base.csv", index=False)
    t_cls, p_cls = stats.ttest_rel(cdf["model_d_f1"], cdf["base_dup_f1"])
    pw_cls = float(stats.wilcoxon(cdf["model_d_f1"], cdf["base_dup_f1"]).pvalue)

    key_pairs = [("ti", "wati"), ("di", "ke"), ("me", "ter"), ("man", "pun"), ("me", "se"), ("ke", "ter"), ("kah", "kan"), ("se", "ter"), ("pe", "se"), ("me", "pe")]
    pair_rows = []
    for a, b in key_pairs:
        ia, ib = labels.index(a), labels.index(b)
        ed = int(cm_d[ia, ib] + cm_d[ib, ia])
        eb = int(cm_b[ia, ib] + cm_b[ib, ia])
        pair_rows.append({
            "pair": f"{a} <-> {b}",
            "base_dup_5seed": eb,
            "model_d_5seed": ed,
            "delta_err": ed - eb,
            "pct_change": (ed - eb) / max(eb, 1) * 100.0,
            "d_i_to_j": int(cm_d[ia, ib]),
            "d_j_to_i": int(cm_d[ib, ia]),
        })
    pair_df = pd.DataFrame(pair_rows)
    pair_df.round(2).to_csv(OUT_DIR / "key_confusion_pairs_5seed_affix_model_d_vs_base.csv", index=False)

    best_d_row = d_sub.loc[d_sub["pooled_f1"].idxmax()]
    f3_d = fp_df[fp_df["fold"] == 3]["model_d_acc"].mean()
    f3_b = fp_df[fp_df["fold"] == 3]["base_dup_acc"].mean()

    report = {
        "n_seeds": len(done_seeds),
        "seeds": done_seeds,
        "n_videos": N,
        "n_classes": C,
        "benchmark_ho_2025": HO_2025,
        "benchmark_ho_2026": HO_2026,
        "best_run_model_d": {
            "run_name": str(best_d_row["run_name"]),
            "seed": int(best_d_row["seed"]),
            "pooled_acc": float(best_d_row["pooled_acc"]),
            "pooled_f1": float(best_d_row["pooled_f1"]),
        },
        "global_5seed": {
            "model_d": {
                "acc_mean": float(d_acc.mean()), "acc_sd": float(d_acc.std(ddof=1)), "acc_ci95": ci95_t(d_acc),
                "f1_mean": float(d_f1.mean()), "f1_sd": float(d_f1.std(ddof=1)), "f1_ci95": ci95_t(d_f1),
                "short_mean": float(d_sh.mean()), "short_sd": float(d_sh.std(ddof=1)),
                "long_mean": float(d_lg.mean()), "long_sd": float(d_lg.std(ddof=1)),
                "gap_train_test_mean": float(d_sub["gap_train_test"].mean()),
                "gap_train_val_mean": float(d_sub["gap_train_val"].mean()),
                "val_loss_mean": float(d_sub["val_loss"].mean()),
                "ece_mean": float(d_sub["ece"].mean()),
                "fold3_mean": float(f3_d),
                "vs_ho2025": {"delta": float(d_acc.mean() - HO_2025), "t": float(t_ho25), "p": float(p_ho25)},
                "vs_ho2026": {"delta": float(d_acc.mean() - HO_2026), "t": float(t_ho26), "p": float(p_ho26)},
            },
            "base_dup": {
                "acc_mean": float(b_acc.mean()), "acc_sd": float(b_acc.std(ddof=1)), "acc_ci95": ci95_t(b_acc),
                "f1_mean": float(b_f1.mean()), "f1_sd": float(b_f1.std(ddof=1)),
                "gap_train_test_mean": float(b_sub["gap_train_test"].mean()),
                "val_loss_mean": float(b_sub["val_loss"].mean()),
                "fold3_mean": float(f3_b),
            },
            "base_pad": {
                "acc_mean": float(p_acc.mean()), "acc_sd": float(p_acc.std(ddof=1)), "acc_ci95": ci95_t(p_acc),
                "gap_train_test_mean": float(p_sub["gap_train_test"].mean()),
                "val_loss_mean": float(p_sub["val_loss"].mean()),
            },
            "paired_5seed_vs_dup": {
                "delta_acc": float((d_acc - b_acc).mean()),
                "delta_acc_sd": float((d_acc - b_acc).std(ddof=1)),
                "shapiro_delta": shapiro_safe(d_acc - b_acc),
                "cohens_d": cohens_d_paired(d_acc, b_acc),
                "ttest_t": float(t_5_db), "ttest_p": float(p_5_db), "wilcoxon_p": w_5_db,
                "wins_model_d": int((d_acc > b_acc).sum()),
                "delta_short": float((d_sh - b_sh).mean()),
                "ttest_short_p": float(stats.ttest_rel(d_sh, b_sh).pvalue),
                "delta_long": float((d_lg - b_lg).mean()),
                "ttest_long_p": float(stats.ttest_rel(d_lg, b_lg).pvalue),
                "levene_p": float(lev_p),
            },
            "paired_5seed_vs_pad": {
                "delta_acc": float((d_acc - p_acc).mean()),
                "cohens_d": cohens_d_paired(d_acc, p_acc),
                "ttest_t": float(t_5_dp), "ttest_p": float(p_5_dp), "wilcoxon_p": w_5_dp,
                "wins_model_d": int((d_acc > p_acc).sum()),
            },
            "paired_25fold_vs_dup": {
                "delta_acc_mean": float(fp_df["delta_acc"].mean()),
                "delta_acc_sd": float(fp_df["delta_acc"].std(ddof=1)),
                "boot_ci95": bootstrap_ci(fp_df["delta_acc"].to_numpy(), n_boot=5000, seed=42),
                "shapiro_delta": shapiro_safe(fp_df["delta_acc"].to_numpy()),
                "wins_model_d": int((fp_df["delta_acc"] > 0).sum()),
                "cohens_d": cohens_d_paired(fp_df["model_d_acc"], fp_df["base_dup_acc"]),
                "ttest_t": float(t25), "ttest_p": float(p25), "wilcoxon_p": pw25,
            },
        },
        "ensemble_5seed": {
            "model_d_mv_acc": float((mv_d == y_true).mean() * 100.0),
            "model_d_mv_f1": float(f1_score(y_true, mv_d, average="macro") * 100.0),
            "model_d_mv_boot_ci95": [round(x * 100, 3) for x in bootstrap_ci((mv_d == y_true).astype(float), n_boot=5000, seed=42)],
            "model_d_mv_vs_ho2026_binom_p": bm26_mv_p,
            "base_dup_mv_acc": float((mv_b == y_true).mean() * 100.0),
            "base_pad_mv_acc": float((mv_p == y_true).mean() * 100.0),
            "mcnemar_mv_vs_dup": mc_mv_db,
            "mcnemar_mv_vs_pad": mc_mv_dp,
        },
        "signer_22_paired": {
            "model_d_mean": float(sdf["model_d_acc"].mean()),
            "model_d_boot_ci95_across_signers": sig_d_boot_ci,
            "delta_vs_dup_mean": float(sdf["delta_vs_dup"].mean()),
            "delta_vs_dup_sd": float(sdf["delta_vs_dup"].std(ddof=1)),
            "delta_vs_dup_boot_ci95": sig_boot_ci,
            "shapiro_delta": shapiro_safe(sdf["delta_vs_dup"].to_numpy()),
            "wins_model_d": int((sdf["delta_vs_dup"] > 0).sum()),
            "cohens_d": cohens_d_paired(sdf["model_d_acc"], sdf["base_dup_acc"]),
            "ttest_t": float(t_sig), "ttest_p": float(p_sig), "wilcoxon_p": pw_sig,
        },
        "per_class_18": {
            "delta_f1_mean": float(cdf["delta_f1"].mean()),
            "wins_model_d": int((cdf["delta_f1"] > 0).sum()),
            "ttest_t": float(t_cls), "ttest_p": float(p_cls), "wilcoxon_p": pw_cls,
            "total_err_5seed_base_dup": int(cm_b.sum() - np.trace(cm_b)),
            "total_err_5seed_model_d": int(cm_d.sum() - np.trace(cm_d)),
            "key_pairs": pair_df.round(2).to_dict(orient="records"),
        },
    }
    (OUT_DIR / "laporan_statistik_affix_model_d_5seed.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Ringkasan konsol
    g = report["global_5seed"]
    e = report["ensemble_5seed"]
    sa = report["signer_22_paired"]
    pc = report["per_class_18"]
    print("\n" + "=" * 96)
    print(f"VALIDASI 5-SEED AFFIX MODEL D (HAND ANGLES 3D + ROT15) vs BASELINE (N={N}, 22 SIGNER)")
    print("=" * 96)
    print(d_sub[["run_name", "pooled_acc", "pooled_f1", "short_acc", "long_acc", "gap_train_test", "val_loss", "ece"]].to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print("\n1. GLOBAL 5-SEED:")
    print(f"   Affix Model D     : Acc {g['model_d']['acc_mean']:.2f} ± {g['model_d']['acc_sd']:.2f}% (CI95 [{g['model_d']['acc_ci95'][0]:.2f}, {g['model_d']['acc_ci95'][1]:.2f}]) | F1 {g['model_d']['f1_mean']:.2f} ± {g['model_d']['f1_sd']:.2f}%")
    print(f"   Baseline Dup (D01): Acc {g['base_dup']['acc_mean']:.2f} ± {g['base_dup']['acc_sd']:.2f}% | Fold 3: {g['base_dup']['fold3_mean']:.2f}% -> {g['model_d']['fold3_mean']:.2f}% | Gap Tr-Te: {g['base_dup']['gap_train_test_mean']:.2f} -> {g['model_d']['gap_train_test_mean']:.2f} pp | ValLoss: {g['base_dup']['val_loss_mean']:.4f} -> {g['model_d']['val_loss_mean']:.4f}")
    p5 = g["paired_5seed_vs_dup"]
    p25d = g["paired_25fold_vs_dup"]
    print(f"   Paired 5-seed vs Dup : Δ={p5['delta_acc']:+.2f} ± {p5['delta_acc_sd']:.2f} pp (menang {p5['wins_model_d']}/{len(done_seeds)}, d={p5['cohens_d']:+.2f}, t-p={p5['ttest_p']:.4f}, W-p={p5['wilcoxon_p']:.4f})")
    print(f"   Paired 5-seed vs Pad : Δ={g['paired_5seed_vs_pad']['delta_acc']:+.2f} pp (menang {g['paired_5seed_vs_pad']['wins_model_d']}/{len(done_seeds)}, t-p={g['paired_5seed_vs_pad']['ttest_p']:.4f})")
    print(f"   Paired 25-fold vs Dup: Δ={p25d['delta_acc_mean']:+.2f} ± {p25d['delta_acc_sd']:.2f} pp (Boot CI95 [{p25d['boot_ci95'][0]:+.2f}, {p25d['boot_ci95'][1]:+.2f}], menang {p25d['wins_model_d']}/25, d={p25d['cohens_d']:+.2f}, t-p={p25d['ttest_p']:.4e}, W-p={p25d['wilcoxon_p']:.4e})")
    print(f"   vs Ho 2025 (68.17%)  : Δ={g['model_d']['vs_ho2025']['delta']:+.2f} pp (t={g['model_d']['vs_ho2025']['t']:.2f}, p={g['model_d']['vs_ho2025']['p']:.4e})")
    print(f"   vs Ho 2026 (81.17%)  : Δ={g['model_d']['vs_ho2026']['delta']:+.2f} pp (t={g['model_d']['vs_ho2026']['t']:.2f}, p={g['model_d']['vs_ho2026']['p']:.4e})")
    print("\n2. ENSEMBLE 5-SEED & McNEMAR:")
    print(f"   Affix Model D MV: {e['model_d_mv_acc']:.2f}% (F1 {e['model_d_mv_f1']:.2f}%, Boot CI95 {e['model_d_mv_boot_ci95']}) vs Ho 2026 binom p={e['model_d_mv_vs_ho2026_binom_p']:.4e}")
    print(f"   vs Base Dup MV ({e['base_dup_mv_acc']:.2f}%): Model D menang {e['mcnemar_mv_vs_dup']['a_win']} vs {e['mcnemar_mv_vs_dup']['b_win']} (McNemar p={e['mcnemar_mv_vs_dup']['p_exact']:.4e})")
    print("\n3. PAIRED 22 SIGNER + BOOTSTRAP 95% CI:")
    print(f"   Model D mean across 22 signers: {sa['model_d_mean']:.2f}% (Boot CI95 [{sa['model_d_boot_ci95_across_signers'][0]:.2f}, {sa['model_d_boot_ci95_across_signers'][1]:.2f}])")
    print(f"   Δ vs Base Dup: {sa['delta_vs_dup_mean']:+.2f} ± {sa['delta_vs_dup_sd']:.2f} pp (Boot CI95 [{sa['delta_vs_dup_boot_ci95'][0]:+.2f}, {sa['delta_vs_dup_boot_ci95'][1]:+.2f}], menang {sa['wins_model_d']}/22, d={sa['cohens_d']:+.2f}, t-p={sa['ttest_p']:.4e}, W-p={sa['wilcoxon_p']:.4e})")
    print(f"\n4. 18 KELAS & PASANGAN KONFUSI 5-SEED (Total error: {pc['total_err_5seed_base_dup']} -> {pc['total_err_5seed_model_d']}, {(pc['total_err_5seed_model_d']-pc['total_err_5seed_base_dup'])/pc['total_err_5seed_base_dup']*100:+.1f}%):")
    print(f"   Paired 18 kelas F1: Δ={pc['delta_f1_mean']:+.2f} pp (Model D menang {pc['wins_model_d']}/18, t-p={pc['ttest_p']:.4e}, W-p={pc['wilcoxon_p']:.4e})")
    print(pair_df.to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    print(f"\nSeluruh hasil tersimpan di: {OUT_DIR}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Validasi 5-Seed + Uji Statistik Affix Model D (HandAngles 3D + Rot15).")
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()

    if args.summary_only:
        jalankan_analisis(args.seeds)
        return

    queue, skipped = [], []
    for s in args.seeds:
        rn = f"{MOD_D_PREFIX}_s{s}"
        if sudah_selesai(RES_DIR / rn):
            skipped.append(rn)
        else:
            queue.append(s)

    print(f"Affix Model D (ANG+R15) | Seeds: {args.seeds}")
    print(f"Sudah selesai (skip): {len(skipped)} -> {skipped}")
    print(f"Akan dijalankan     : {len(queue)} run (~{len(queue) * EST_MENIT_PER_RUN:.0f} menit di GPU)")
    for idx, s in enumerate(queue, 1):
        print(f"  [{idx}/{len(queue)}] {MOD_D_PREFIX}_s{s}")

    if args.dry_run:
        print("\n[DRY-RUN] Tidak ada training yang dijalankan.")
        jalankan_analisis(args.seeds)
        return

    t_all = time.time()
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    for idx, s in enumerate(queue, 1):
        rn = f"{MOD_D_PREFIX}_s{s}"
        rdir = RES_DIR / rn
        print("\n" + "#" * 88)
        print(f"# [{idx}/{len(queue)}] {rn} (seed={s})")
        print("#" * 88)
        t0 = time.time()
        proc = subprocess.run(bangun_perintah(s), env=env)
        dur = (time.time() - t0) / 60.0
        if sudah_selesai(rdir):
            note = "" if proc.returncode == 0 else f" (teardown exit={proc.returncode}, output lengkap)"
            print(f"[OK] {rn} selesai dalam {dur:.1f} menit{note}")
        else:
            print(f"[GAGAL] {rn} tidak menghasilkan output lengkap (exit={proc.returncode})")
            sys.exit(1)

    print(f"\nSeluruh antrean Affix Model D 5-seed selesai dalam {(time.time() - t_all) / 60.0:.1f} menit.")
    jalankan_analisis(args.seeds)


if __name__ == "__main__":
    main()
