r"""
Analisis Statistik Menyeluruh untuk Kategori SIBI (Alphabet 26 Kelas / Number 41 Kelas / Affix 18 Kelas):
  - M11 Duplicate (D01_<cat>_m11_dup_s{7,42,123,999,2024})
  - M11 Zero-Pad  (A00_<cat>_m11_pad_s{7,42,123,999,2024})

Cakupan uji statistik (100% dari berkas keluaran eksperimen asli):
  1. Global 5-seed & 25 fold-run: Mean ± SD, 95% CI, paired t-test, Wilcoxon, Cohen's d,
     Levene variance test, serta one-sample t-test vs benchmark Patricia Ho & Handri Santoso (2025).
  2. Uji McNemar tingkat sampel per seed & pada 5-seed majority-vote ensemble (plus 10-run ensemble).
  3. Variansi antar fold (Kruskal-Wallis).
  4. Analisis 22 Signer: Spearman rho + Bootstrap 95% CI (2.000 resample) terhadap %video_pendek
     & laju deteksi MediaPipe, residual durasi, serta paired test 22 signer (Dup vs Pad).
  5. Analisis Per-Kelas & Confusion Matrix agregat 5-seed: top-10 pasangan konfusi simetris & berarah.
  6. Akurasi per bin panjang frame + Chi-square N<30 vs N>=30.
  7. Kalibrasi Confidence (ECE, Mann-Whitney) & Aktivasi Gate Bibir pada seed terbaik.

Contoh:
  .\.venv\Scripts\python.exe scripts/analyze_category_statistics.py --category alphabet
  .\.venv\Scripts\python.exe scripts/analyze_category_statistics.py --category number
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

BASE = Path(r"C:\Users\PENS\Documents\nia\skripshy")
SEEDS = [7, 42, 123, 999, 2024]

BENCH = {
    "alphabet": {"ho_2025": 93.94, "title": "ALPHABET (26 KELAS)"},
    "number": {"ho_2025": 91.48, "title": "NUMBER (41 KELAS)"},
    "affix": {"ho_2025": 68.17, "ho_2026": 81.17, "title": "AFFIX (18 KELAS)"},
}


def ci95_t(vals: np.ndarray) -> tuple[float, float]:
    vals = np.asarray(vals, float)
    m = vals.mean()
    se = vals.std(ddof=1) / np.sqrt(len(vals))
    tcrit = stats.t.ppf(0.975, df=len(vals) - 1)
    return float(m - tcrit * se), float(m + tcrit * se)


def cohens_d_paired(a: np.ndarray, b: np.ndarray) -> float:
    diff = np.asarray(a, float) - np.asarray(b, float)
    sd = diff.std(ddof=1)
    return float(diff.mean() / sd) if sd > 1e-12 else 0.0


def bootstrap_ci(vals: np.ndarray, stat_fn=np.mean, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    vals = np.asarray(vals, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    boots = np.apply_along_axis(stat_fn, 1, vals[idx])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi)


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
    b_only = int((ok_a & ~ok_b).sum())
    c_only = int((~ok_a & ok_b).sum())
    n_disc = b_only + c_only
    if n_disc == 0:
        return {"a_win": 0, "b_win": 0, "n_disc": 0, "chi2_cc": 0.0, "p_exact": 1.0}
    chi2_cc = ((abs(b_only - c_only) - 1) ** 2) / n_disc if abs(b_only - c_only) >= 1 else 0.0
    p_exact = float(stats.binomtest(min(b_only, c_only), n_disc, 0.5, alternative="two-sided").pvalue)
    return {"a_win": b_only, "b_win": c_only, "n_disc": n_disc, "chi2_cc": float(chi2_cc), "p_exact": p_exact}


def spearman_boot_ci(x, y, n_boot: int = 2000, seed: int = 0) -> dict:
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = ~(np.isnan(x) | np.isnan(y))
    x, y = x[m], y[m]
    if len(x) < 5 or np.nanstd(x) < 1e-12 or np.nanstd(y) < 1e-12:
        return {"n": int(len(x)), "rho": np.nan, "p": np.nan, "ci_lo": np.nan, "ci_hi": np.nan}
    rho, p = stats.spearmanr(x, y)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(x), len(x))
        if len(set(x[idx])) < 2 or len(set(y[idx])) < 2:
            continue
        boots.append(stats.spearmanr(x[idx], y[idx])[0])
    lo, hi = np.percentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan)
    return {"n": int(len(x)), "rho": float(rho), "p": float(p), "ci_lo": float(lo), "ci_hi": float(hi)}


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


def load_preds(res_dir: Path, prefix: str) -> dict[int, pd.DataFrame]:
    out = {}
    for s in SEEDS:
        df = pd.read_csv(res_dir / f"{prefix}_s{s}" / "predictions.csv")
        df = df.sort_values("file").reset_index(drop=True)
        out[s] = df
    return out


def analyze_category(cat: str) -> None:
    feat_dir = BASE / f"features_{cat}"
    res_dir = BASE / f"results_{cat}"
    out_dir = res_dir / "analysis" / "statistik"
    out_dir.mkdir(parents=True, exist_ok=True)

    dup_pref = f"D01_{cat}_m11_dup"
    pad_pref = f"A00_{cat}_m11_pad"
    ho25 = BENCH[cat]["ho_2025"]

    ring = pd.read_csv(res_dir / "analysis" / f"ringkasan_5seed_{cat}.csv")
    agg = json.loads((res_dir / "analysis" / f"agregasi_5seed_{cat}.json").read_text(encoding="utf-8"))
    best_dup_run = agg["methods"]["dup"]["best_run_name"]
    labels = pd.read_csv(res_dir / best_dup_run / "per_class.csv")["kelas"].astype(str).tolist()
    C = len(labels)

    dup_preds = load_preds(res_dir, dup_pref)
    pad_preds = load_preds(res_dir, pad_pref)
    ref_files = dup_preds[SEEDS[0]]["file"].tolist()
    null_counts = {}
    for name, pdict in [("dup", dup_preds), ("pad", pad_preds)]:
        for s in SEEDS:
            assert pdict[s]["file"].tolist() == ref_files
            nc = int(pdict[s][["file", "y_true", "y_pred", "conf", "n_frames", "subject", "fold"]].isna().sum().sum())
            null_counts[f"{name}_s{s}"] = nc

    report: dict = {
        "category": cat,
        "n_videos": len(ref_files),
        "n_classes": C,
        "benchmark_ho_2025": ho25,
        "data_integrity": {
            "total_null_prediction_cells": int(sum(null_counts.values())),
            "aligned_files_all_seeds": True,
        },
    }

    # 1. Global 5-seed & 25 fold-run
    d5 = ring[ring["method"] == "dup"].sort_values("seed")
    p5 = ring[ring["method"] == "pad"].sort_values("seed")
    d_acc, p_acc = d5["pooled_acc"].to_numpy(), p5["pooled_acc"].to_numpy()
    d_f1, p_f1 = d5["pooled_f1"].to_numpy(), p5["pooled_f1"].to_numpy()
    d_sh, p_sh = d5["short_pooled_acc"].to_numpy(), p5["short_pooled_acc"].to_numpy()
    d_lg, p_lg = d5["long_pooled_acc"].to_numpy(), p5["long_pooled_acc"].to_numpy()

    fold_pairs = []
    for s in SEEDS:
        fd = pd.read_csv(res_dir / f"{dup_pref}_s{s}" / "fold_metrics.csv")
        fp = pd.read_csv(res_dir / f"{pad_pref}_s{s}" / "fold_metrics.csv")
        fd = fd[fd["subset"] == "semua"].set_index("fold")
        fp = fp[fp["subset"] == "semua"].set_index("fold")
        for f in range(5):
            fold_pairs.append({
                "seed": s, "fold": f,
                "dup_acc": float(fd.loc[f, "acc"]) * 100.0,
                "pad_acc": float(fp.loc[f, "acc"]) * 100.0,
                "dup_f1": float(fd.loc[f, "macro_f1"]) * 100.0,
                "pad_f1": float(fp.loc[f, "macro_f1"]) * 100.0,
                "delta_acc": (float(fd.loc[f, "acc"]) - float(fp.loc[f, "acc"])) * 100.0,
                "delta_f1": (float(fd.loc[f, "macro_f1"]) - float(fp.loc[f, "macro_f1"])) * 100.0,
            })
    fp_df = pd.DataFrame(fold_pairs)
    fp_df.to_csv(out_dir / f"paired_25fold_{cat}.csv", index=False)

    t25, p25 = stats.ttest_rel(fp_df["dup_acc"], fp_df["pad_acc"])
    w25, pw25 = stats.wilcoxon(fp_df["dup_acc"], fp_df["pad_acc"])
    t25_f1, p25_f1 = stats.ttest_rel(fp_df["dup_f1"], fp_df["pad_f1"])
    w25_f1, pw25_f1 = stats.wilcoxon(fp_df["dup_f1"], fp_df["pad_f1"])
    lev_stat, lev_p = stats.levene(d_acc, p_acc)
    t_b25_d, p_b25_d = stats.ttest_1samp(d_acc, ho25)
    t_b25_p, p_b25_p = stats.ttest_1samp(p_acc, ho25)
    ho26 = BENCH[cat].get("ho_2026")
    vs_ho26_d, vs_ho26_p = None, None
    if ho26 is not None:
        t_b26_d, p_b26_d = stats.ttest_1samp(d_acc, ho26)
        t_b26_p, p_b26_p = stats.ttest_1samp(p_acc, ho26)
        vs_ho26_d = {"delta": float(d_acc.mean() - ho26), "t": float(t_b26_d), "p": float(p_b26_d)}
        vs_ho26_p = {"delta": float(p_acc.mean() - ho26), "t": float(t_b26_p), "p": float(p_b26_p)}

    report["global_5seed"] = {
        "dup": {
            "acc_mean": float(d_acc.mean()), "acc_sd": float(d_acc.std(ddof=1)), "acc_ci95": ci95_t(d_acc),
            "f1_mean": float(d_f1.mean()), "f1_sd": float(d_f1.std(ddof=1)), "f1_ci95": ci95_t(d_f1),
            "short_mean": float(d_sh.mean()), "short_sd": float(d_sh.std(ddof=1)),
            "long_mean": float(d_lg.mean()), "long_sd": float(d_lg.std(ddof=1)),
            "gap_train_test_mean": float(d5["gap_train_test"].mean()),
            "vs_ho2025": {"delta": float(d_acc.mean() - ho25), "t": float(t_b25_d), "p": float(p_b25_d)},
            **({"vs_ho2026": vs_ho26_d} if vs_ho26_d is not None else {}),
        },
        "pad": {
            "acc_mean": float(p_acc.mean()), "acc_sd": float(p_acc.std(ddof=1)), "acc_ci95": ci95_t(p_acc),
            "f1_mean": float(p_f1.mean()), "f1_sd": float(p_f1.std(ddof=1)), "f1_ci95": ci95_t(p_f1),
            "short_mean": float(p_sh.mean()), "short_sd": float(p_sh.std(ddof=1)),
            "long_mean": float(p_lg.mean()), "long_sd": float(p_lg.std(ddof=1)),
            "gap_train_test_mean": float(p5["gap_train_test"].mean()),
            "vs_ho2025": {"delta": float(p_acc.mean() - ho25), "t": float(t_b25_p), "p": float(p_b25_p)},
            **({"vs_ho2026": vs_ho26_p} if vs_ho26_p is not None else {}),
        },
        "paired_5seed": {
            "delta_acc": float((d_acc - p_acc).mean()),
            "delta_acc_sd": float((d_acc - p_acc).std(ddof=1)),
            "shapiro_delta_acc": shapiro_safe(d_acc - p_acc),
            "cohens_d_acc": cohens_d_paired(d_acc, p_acc),
            "ttest_acc_t": float(stats.ttest_rel(d_acc, p_acc).statistic),
            "ttest_acc_p": float(stats.ttest_rel(d_acc, p_acc).pvalue),
            "wilcoxon_acc_p": float(stats.wilcoxon(d_acc, p_acc).pvalue),
            "delta_f1": float((d_f1 - p_f1).mean()),
            "cohens_d_f1": cohens_d_paired(d_f1, p_f1),
            "ttest_f1_p": float(stats.ttest_rel(d_f1, p_f1).pvalue),
            "wilcoxon_f1_p": float(stats.wilcoxon(d_f1, p_f1).pvalue),
            "delta_short": float((d_sh - p_sh).mean()),
            "cohens_d_short": cohens_d_paired(d_sh, p_sh),
            "ttest_short_p": float(stats.ttest_rel(d_sh, p_sh).pvalue),
            "wilcoxon_short_p": float(stats.wilcoxon(d_sh, p_sh).pvalue),
            "delta_long": float((d_lg - p_lg).mean()),
            "cohens_d_long": cohens_d_paired(d_lg, p_lg),
            "ttest_long_p": float(stats.ttest_rel(d_lg, p_lg).pvalue),
            "wilcoxon_long_p": float(stats.wilcoxon(d_lg, p_lg).pvalue),
            "levene_sd_stat": float(lev_stat),
            "levene_sd_p": float(lev_p),
        },
        "paired_25fold": {
            "delta_acc_mean": float(fp_df["delta_acc"].mean()),
            "delta_acc_sd": float(fp_df["delta_acc"].std(ddof=1)),
            "delta_acc_boot_ci95": bootstrap_ci(fp_df["delta_acc"].to_numpy()),
            "shapiro_delta_acc": shapiro_safe(fp_df["delta_acc"].to_numpy()),
            "dup_wins": int((fp_df["delta_acc"] > 0).sum()),
            "pad_wins": int((fp_df["delta_acc"] < 0).sum()),
            "ties": int((fp_df["delta_acc"] == 0).sum()),
            "cohens_d": cohens_d_paired(fp_df["dup_acc"], fp_df["pad_acc"]),
            "ttest_t": float(t25), "ttest_p": float(p25), "wilcoxon_p": float(pw25),
            "delta_f1_mean": float(fp_df["delta_f1"].mean()),
            "cohens_d_f1": cohens_d_paired(fp_df["dup_f1"], fp_df["pad_f1"]),
            "ttest_f1_p": float(p25_f1), "wilcoxon_f1_p": float(pw25_f1),
        },
    }

    # 2. McNemar & 5-seed ensemble
    mcnemar_rows = []
    for s in SEEDS:
        ok_d = (dup_preds[s]["y_true"] == dup_preds[s]["y_pred"]).to_numpy()
        ok_p = (pad_preds[s]["y_true"] == pad_preds[s]["y_pred"]).to_numpy()
        mc = mcnemar_exact(ok_d, ok_p)
        mcnemar_rows.append({"scope": f"seed_{s}", "dup_acc": ok_d.mean() * 100, "pad_acc": ok_p.mean() * 100, **mc})

    N = len(ref_files)
    y_true = dup_preds[SEEDS[0]]["y_true"].to_numpy()

    def mv_from(pdict):
        votes = np.zeros((N, C), dtype=np.float64)
        for s in SEEDS:
            yp, cf = pdict[s]["y_pred"].to_numpy(), pdict[s]["conf"].to_numpy()
            votes[np.arange(N), yp] += 1.0 + 1e-3 * cf
        return votes.argmax(axis=1)

    mv_dup = mv_from(dup_preds)
    mv_pad = mv_from(pad_preds)
    v10 = np.zeros((N, C), dtype=np.float64)
    for d_map in (dup_preds, pad_preds):
        for s in SEEDS:
            yp, cf = d_map[s]["y_pred"].to_numpy(), d_map[s]["conf"].to_numpy()
            v10[np.arange(N), yp] += 1.0 + 1e-3 * cf
    mv_10 = v10.argmax(axis=1)

    mc_mv = mcnemar_exact(mv_dup == y_true, mv_pad == y_true)
    mcnemar_rows.append({
        "scope": "5seed_majority_vote",
        "dup_acc": accuracy_score(y_true, mv_dup) * 100,
        "pad_acc": accuracy_score(y_true, mv_pad) * 100,
        **mc_mv,
    })
    mc_df = pd.DataFrame(mcnemar_rows)
    mc_df.to_csv(out_dir / f"mcnemar_tests_{cat}.csv", index=False)

    ok_mv_dup = (mv_dup == y_true)
    ok_mv_pad = (mv_pad == y_true)
    ok_mv_10 = (mv_10 == y_true)
    bm_p_dup = float(stats.binomtest(int(ok_mv_dup.sum()), N, ho25 / 100.0, alternative="two-sided").pvalue)
    bm_p_pad = float(stats.binomtest(int(ok_mv_pad.sum()), N, ho25 / 100.0, alternative="two-sided").pvalue)
    bm_p_10 = float(stats.binomtest(int(ok_mv_10.sum()), N, ho25 / 100.0, alternative="two-sided").pvalue)

    report["ensemble_5seed"] = {
        "dup_mv_acc": float(accuracy_score(y_true, mv_dup) * 100),
        "dup_mv_acc_boot_ci95": [round(x * 100, 3) for x in bootstrap_ci(ok_mv_dup.astype(float))],
        "dup_mv_f1": float(f1_score(y_true, mv_dup, average="macro") * 100),
        "dup_mv_vs_ho2025_binom_p": bm_p_dup,
        "pad_mv_acc": float(accuracy_score(y_true, mv_pad) * 100),
        "pad_mv_acc_boot_ci95": [round(x * 100, 3) for x in bootstrap_ci(ok_mv_pad.astype(float))],
        "pad_mv_f1": float(f1_score(y_true, mv_pad, average="macro") * 100),
        "pad_mv_vs_ho2025_binom_p": bm_p_pad,
        "combined_10run_acc": float(accuracy_score(y_true, mv_10) * 100),
        "combined_10run_f1": float(f1_score(y_true, mv_10, average="macro") * 100),
        "combined_10run_vs_ho2025_binom_p": bm_p_10,
        "mcnemar_mv_chi2": float(mc_mv["chi2_cc"]),
        "mcnemar_mv_p": float(mc_mv["p_exact"]),
    }

    # 3. Fold variance
    fold_summary = fp_df.groupby("fold").agg(
        dup_acc_mean=("dup_acc", "mean"), dup_acc_sd=("dup_acc", "std"),
        pad_acc_mean=("pad_acc", "mean"), pad_acc_sd=("pad_acc", "std"),
        delta_mean=("delta_acc", "mean"),
    ).reset_index()
    kw_d = stats.kruskal(*[fp_df[fp_df["fold"] == f]["dup_acc"].to_numpy() for f in range(5)])
    kw_p = stats.kruskal(*[fp_df[fp_df["fold"] == f]["pad_acc"].to_numpy() for f in range(5)])
    fold_summary.round(3).to_csv(out_dir / f"fold_summary_5seed_{cat}.csv", index=False)
    report["fold_variance"] = {
        "dup_kruskal_H": float(kw_d.statistic), "dup_kruskal_p": float(kw_d.pvalue),
        "pad_kruskal_H": float(kw_p.statistic), "pad_kruskal_p": float(kw_p.pvalue),
        "by_fold": fold_summary.round(3).to_dict(orient="records"),
    }

    # 4. 22 Signers + Spearman
    raw = np.load(feat_dir / "features_345.npz", allow_pickle=True)
    raw_idx = {str(f): i for i, f in enumerate(raw["files"])}
    order = np.array([raw_idx[f] for f in ref_files])
    fm_raw = raw["frame_mask"][order].astype(bool)
    cm_raw = raw["component_mask"][order].astype(bool)
    n_valid = fm_raw.sum(axis=1).clip(min=1)

    base_df = dup_preds[SEEDS[0]][["file", "y_true", "n_frames", "subject", "fold"]].copy()
    base_df["det_lh"] = (cm_raw[:, :, 0] & fm_raw).sum(axis=1) / n_valid
    base_df["det_rh"] = (cm_raw[:, :, 1] & fm_raw).sum(axis=1) / n_valid
    base_df["det_any_hand"] = ((cm_raw[:, :, 0] | cm_raw[:, :, 1]) & fm_raw).sum(axis=1) / n_valid
    base_df["det_both_hand"] = ((cm_raw[:, :, 0] & cm_raw[:, :, 1]) & fm_raw).sum(axis=1) / n_valid
    base_df["det_lips"] = (cm_raw[:, :, 3] & fm_raw).sum(axis=1) / n_valid

    signer_rows = []
    short_all = (base_df["n_frames"] < 30).to_numpy()
    for sub in sorted(base_df["subject"].unique()):
        m = (base_df["subject"] == sub).to_numpy()
        d_s = [float((dup_preds[s]["y_true"][m] == dup_preds[s]["y_pred"][m]).mean() * 100) for s in SEEDS]
        p_s = [float((pad_preds[s]["y_true"][m] == pad_preds[s]["y_pred"][m]).mean() * 100) for s in SEEDS]
        d_sh_s = [float((dup_preds[s]["y_true"][m & short_all] == dup_preds[s]["y_pred"][m & short_all]).mean() * 100) for s in SEEDS] if (m & short_all).any() else [np.nan]
        d_lg_s = [float((dup_preds[s]["y_true"][m & ~short_all] == dup_preds[s]["y_pred"][m & ~short_all]).mean() * 100) for s in SEEDS] if (m & ~short_all).any() else [np.nan]
        signer_rows.append({
            "signer": int(sub), "fold": int(base_df.loc[m, "fold"].iloc[0]),
            "n_video": int(m.sum()), "n_pendek": int((m & short_all).sum()), "n_panjang": int((m & ~short_all).sum()),
            "persen_pendek": float((m & short_all).sum() / m.sum() * 100),
            "mean_frames": float(base_df.loc[m, "n_frames"].mean()),
            "det_any_hand_pct": float(base_df.loc[m, "det_any_hand"].mean() * 100),
            "det_both_hand_pct": float(base_df.loc[m, "det_both_hand"].mean() * 100),
            "det_lips_pct": float(base_df.loc[m, "det_lips"].mean() * 100),
            "dup_acc": float(np.mean(d_s)), "dup_sd": float(np.std(d_s, ddof=1)),
            "dup_short": float(np.nanmean(d_sh_s)) if not np.all(np.isnan(d_sh_s)) else np.nan,
            "dup_long": float(np.nanmean(d_lg_s)) if not np.all(np.isnan(d_lg_s)) else np.nan,
            "pad_acc": float(np.mean(p_s)), "pad_sd": float(np.std(p_s, ddof=1)),
            "delta_dup_pad": float(np.mean(d_s) - np.mean(p_s)),
        })
    sdf = pd.DataFrame(signer_rows)
    sh_ok = sdf["n_pendek"] >= 10
    lg_ok = sdf["n_panjang"] >= 10
    m_sh = float(sdf.loc[sh_ok, "dup_short"].mean()) if sh_ok.any() else np.nan
    m_lg = float(sdf.loc[lg_ok, "dup_long"].mean()) if lg_ok.any() else np.nan
    sdf["dup_harapan_durasi"] = (sdf["persen_pendek"] / 100.0) * m_sh + (1 - sdf["persen_pendek"] / 100.0) * m_lg
    sdf["dup_residual"] = sdf["dup_acc"] - sdf["dup_harapan_durasi"]
    sdf.round(3).to_csv(out_dir / f"per_signer_22_{cat}.csv", index=False)

    t_sig, p_sig = stats.ttest_rel(sdf["dup_acc"], sdf["pad_acc"])
    w_sig, pw_sig = stats.wilcoxon(sdf["dup_acc"], sdf["pad_acc"])

    corr_rows = []
    for name, x, y in [
        ("Dup acc_semua vs %pendek", sdf["persen_pendek"], sdf["dup_acc"]),
        ("Dup acc_N>=30 vs %pendek", sdf.loc[lg_ok, "persen_pendek"], sdf.loc[lg_ok, "dup_long"]),
        ("Dup acc_N<30 vs %pendek", sdf.loc[sh_ok, "persen_pendek"], sdf.loc[sh_ok, "dup_short"]),
        ("Pad acc_semua vs %pendek", sdf["persen_pendek"], sdf["pad_acc"]),
        ("Dup acc_semua vs mean_frames", sdf["mean_frames"], sdf["dup_acc"]),
        ("Dup acc_semua vs det_any_hand%", sdf["det_any_hand_pct"], sdf["dup_acc"]),
        ("Dup acc_semua vs det_both_hand%", sdf["det_both_hand_pct"], sdf["dup_acc"]),
        ("Dup acc_semua vs det_lips%", sdf["det_lips_pct"], sdf["dup_acc"]),
    ]:
        corr_rows.append({"hubungan": name, **spearman_boot_ci(x, y)})
    corr_df = pd.DataFrame(corr_rows)
    corr_df.round(4).to_csv(out_dir / f"korelasi_signer_{cat}.csv", index=False)

    report["signer_analysis"] = {
        "n_signers": int(len(sdf)),
        "dup_min": float(sdf["dup_acc"].min()), "dup_max": float(sdf["dup_acc"].max()),
        "dup_iqr": float(sdf["dup_acc"].quantile(0.75) - sdf["dup_acc"].quantile(0.25)),
        "pad_min": float(sdf["pad_acc"].min()), "pad_max": float(sdf["pad_acc"].max()),
        "paired_22signer_delta": float(sdf["delta_dup_pad"].mean()),
        "paired_22signer_delta_sd": float(sdf["delta_dup_pad"].std(ddof=1)),
        "paired_22signer_boot_ci95": bootstrap_ci(sdf["delta_dup_pad"].to_numpy()),
        "paired_22signer_shapiro": shapiro_safe(sdf["delta_dup_pad"].to_numpy()),
        "paired_22signer_cohens_d": cohens_d_paired(sdf["dup_acc"], sdf["pad_acc"]),
        "paired_22signer_dup_wins": int((sdf["delta_dup_pad"] > 0).sum()),
        "paired_22signer_ttest_t": float(t_sig),
        "paired_22signer_ttest_p": float(p_sig),
        "paired_22signer_wilcoxon_p": float(pw_sig),
        "hardest_5_signers": sdf.sort_values("dup_acc").head(5)[["signer", "fold", "n_video", "persen_pendek", "dup_acc", "pad_acc", "dup_residual"]].round(2).to_dict(orient="records"),
        "easiest_5_signers": sdf.sort_values("dup_acc", ascending=False).head(5)[["signer", "fold", "n_video", "persen_pendek", "dup_acc", "pad_acc"]].round(2).to_dict(orient="records"),
        "correlations": corr_df.round(4).to_dict(orient="records"),
    }

    # 5. Confusion pairs & Per-Class 5-seed
    cm5_dup = np.zeros((C, C), dtype=np.int64)
    cm5_pad = np.zeros((C, C), dtype=np.int64)
    cls_f1_dup = {c: [] for c in range(C)}
    cls_f1_pad = {c: [] for c in range(C)}
    for s in SEEDS:
        cm5_dup += confusion_matrix(dup_preds[s]["y_true"], dup_preds[s]["y_pred"], labels=list(range(C)))
        cm5_pad += confusion_matrix(pad_preds[s]["y_true"], pad_preds[s]["y_pred"], labels=list(range(C)))
        _, _, fd_arr, _ = precision_recall_fscore_support(dup_preds[s]["y_true"], dup_preds[s]["y_pred"], labels=list(range(C)), zero_division=0)
        _, _, fp_arr, _ = precision_recall_fscore_support(pad_preds[s]["y_true"], pad_preds[s]["y_pred"], labels=list(range(C)), zero_division=0)
        for c in range(C):
            cls_f1_dup[c].append(float(fd_arr[c] * 100))
            cls_f1_pad[c].append(float(fp_arr[c] * 100))
    tot_d = int(cm5_dup.sum() - np.trace(cm5_dup))
    tot_p = int(cm5_pad.sum() - np.trace(cm5_pad))
    sym_pairs = []
    for i in range(C):
        for j in range(i + 1, C):
            ed, ep = int(cm5_dup[i, j] + cm5_dup[j, i]), int(cm5_pad[i, j] + cm5_pad[j, i])
            if ed > 0 or ep > 0:
                sym_pairs.append({
                    "pair": f"{labels[i]} <-> {labels[j]}",
                    "i_to_j_dup": int(cm5_dup[i, j]), "j_to_i_dup": int(cm5_dup[j, i]),
                    "total_5seed_dup": ed, "pct_all_err_dup": ed / max(tot_d, 1) * 100,
                    "total_5seed_pad": ep, "pct_all_err_pad": ep / max(tot_p, 1) * 100,
                })
    pair_df = pd.DataFrame(sym_pairs).sort_values("total_5seed_dup", ascending=False).reset_index(drop=True)
    pair_df["cum_pct_err_dup"] = pair_df["pct_all_err_dup"].cumsum()
    pair_df.round(2).to_csv(out_dir / f"top_confusion_pairs_5seed_{cat}.csv", index=False)

    cls_rows = []
    for c in range(C):
        mc = (base_df["y_true"] == c).to_numpy()
        da, pa = np.array(cls_f1_dup[c]), np.array(cls_f1_pad[c])
        _, p_c = stats.ttest_rel(da, pa)
        cls_rows.append({
            "kelas": labels[c],
            "n": int(mc.sum()),
            "persen_pendek": float((base_df.loc[mc, "n_frames"] < 30).mean() * 100),
            "mean_frames": float(base_df.loc[mc, "n_frames"].mean()),
            "det_any_hand_pct": float(base_df.loc[mc, "det_any_hand"].mean() * 100),
            "det_both_hand_pct": float(base_df.loc[mc, "det_both_hand"].mean() * 100),
            "det_lh_pct": float(base_df.loc[mc, "det_lh"].mean() * 100),
            "det_rh_pct": float(base_df.loc[mc, "det_rh"].mean() * 100),
            "det_lips_pct": float(base_df.loc[mc, "det_lips"].mean() * 100),
            "dup_f1_mean": float(da.mean()),
            "dup_f1_sd": float(da.std(ddof=1)),
            "pad_f1_mean": float(pa.mean()),
            "pad_f1_sd": float(pa.std(ddof=1)),
            "delta_f1": float((da - pa).mean()),
            "cohens_d": cohens_d_paired(da, pa),
            "ttest_p": float(p_c),
        })
    cdf = pd.DataFrame(cls_rows).sort_values("dup_f1_mean", ascending=False).reset_index(drop=True)
    cdf.round(3).to_csv(out_dir / f"per_class_stats_5seed_{cat}.csv", index=False)

    t_cls, p_cls = stats.ttest_rel(cdf["dup_f1_mean"], cdf["pad_f1_mean"])
    w_cls, pw_cls = stats.wilcoxon(cdf["dup_f1_mean"], cdf["pad_f1_mean"])
    cls_corr = {
        "f1_vs_persen_pendek": spearman_boot_ci(cdf["persen_pendek"], cdf["dup_f1_mean"]),
        "f1_vs_mean_frames": spearman_boot_ci(cdf["mean_frames"], cdf["dup_f1_mean"]),
        "f1_vs_det_any_hand": spearman_boot_ci(cdf["det_any_hand_pct"], cdf["dup_f1_mean"]),
        "f1_vs_det_both_hand": spearman_boot_ci(cdf["det_both_hand_pct"], cdf["dup_f1_mean"]),
        "f1_vs_det_lips": spearman_boot_ci(cdf["det_lips_pct"], cdf["dup_f1_mean"]),
    }

    report["confusion"] = {
        "total_pred_5seed": int(cm5_dup.sum()),
        "total_err_5seed_dup": tot_d, "total_err_5seed_pad": tot_p,
        "top5_cum_pct_dup": float(pair_df.head(5)["pct_all_err_dup"].sum()),
        "top10_cum_pct_dup": float(pair_df.head(10)["pct_all_err_dup"].sum()),
        "top10_pairs": pair_df.head(10).round(2).to_dict(orient="records"),
    }
    report["per_class_analysis"] = {
        "paired_all_classes_delta_f1": float(cdf["delta_f1"].mean()),
        "paired_all_classes_dup_wins": int((cdf["delta_f1"] > 0).sum()),
        "paired_all_classes_ttest_t": float(t_cls),
        "paired_all_classes_ttest_p": float(p_cls),
        "paired_all_classes_wilcoxon_p": float(pw_cls),
        "sig_classes_p_lt_005": cdf[cdf["ttest_p"] < 0.05][["kelas", "dup_f1_mean", "pad_f1_mean", "delta_f1", "ttest_p"]].round(4).to_dict(orient="records"),
        "top5_classes": cdf.head(5)[["kelas", "n", "dup_f1_mean", "dup_f1_sd", "pad_f1_mean", "delta_f1"]].round(2).to_dict(orient="records"),
        "bottom5_classes": cdf.tail(5)[["kelas", "n", "dup_f1_mean", "dup_f1_sd", "pad_f1_mean", "delta_f1"]].round(2).to_dict(orient="records"),
        "class_correlations": cls_corr,
    }

    # 6. Length bins + Chi-square
    bins = [0, 19, 24, 29, 34, 44, 100]
    blabels = ["10-19", "20-24", "25-29", "30-34", "35-44", "45-90"]
    nf = base_df["n_frames"].to_numpy()
    bcat = pd.cut(nf, bins=bins, labels=blabels)
    bin_rows = []
    for bl in blabels:
        mb = np.asarray(bcat == bl, dtype=bool)
        if not mb.any():
            continue
        d_b = [float((dup_preds[s]["y_true"][mb] == dup_preds[s]["y_pred"][mb]).mean() * 100) for s in SEEDS]
        p_b = [float((pad_preds[s]["y_true"][mb] == pad_preds[s]["y_pred"][mb]).mean() * 100) for s in SEEDS]
        bin_rows.append({
            "bin_frames": bl, "n_video": int(mb.sum()),
            "dup_acc_mean": float(np.mean(d_b)), "dup_acc_sd": float(np.std(d_b, ddof=1)),
            "pad_acc_mean": float(np.mean(p_b)), "pad_acc_sd": float(np.std(p_b, ddof=1)),
            "delta_dup_pad": float(np.mean(d_b) - np.mean(p_b)),
        })
    bdf = pd.DataFrame(bin_rows)
    bdf.round(2).to_csv(out_dir / f"accuracy_by_length_bin_{cat}.csv", index=False)

    ok_all_d = np.concatenate([(dup_preds[s]["y_true"] == dup_preds[s]["y_pred"]).to_numpy() for s in SEEDS])
    ok_all_p = np.concatenate([(pad_preds[s]["y_true"] == pad_preds[s]["y_pred"]).to_numpy() for s in SEEDS])
    nf_all = np.tile(nf, len(SEEDS))
    sh_all = np.tile(nf < 30, len(SEEDS))
    chi2_d, p_len_d, _, _ = stats.chi2_contingency([[int((ok_all_d & sh_all).sum()), int((~ok_all_d & sh_all).sum())], [int((ok_all_d & ~sh_all).sum()), int((~ok_all_d & ~sh_all).sum())]])
    chi2_p, p_len_p, _, _ = stats.chi2_contingency([[int((ok_all_p & sh_all).sum()), int((~ok_all_p & sh_all).sum())], [int((ok_all_p & ~sh_all).sum()), int((~ok_all_p & ~sh_all).sum())]])
    _, mw_len_d = stats.mannwhitneyu(nf_all[ok_all_d], nf_all[~ok_all_d], alternative="greater")
    _, mw_len_p = stats.mannwhitneyu(nf_all[ok_all_p], nf_all[~ok_all_p], alternative="greater")
    report["length_analysis"] = {
        "n_short_videos": int((nf < 30).sum()),
        "n_long_videos": int((nf >= 30).sum()),
        "pct_short_videos": float((nf < 30).mean() * 100),
        "bins": bdf.round(2).to_dict(orient="records"),
        "dup_short_vs_long_chi2": float(chi2_d),
        "dup_short_vs_long_cramers_v": float(np.sqrt(chi2_d / len(ok_all_d))),
        "dup_short_vs_long_p": float(p_len_d),
        "dup_frames_correct_vs_wrong_mw_p": float(mw_len_d),
        "pad_short_vs_long_chi2": float(chi2_p),
        "pad_short_vs_long_cramers_v": float(np.sqrt(chi2_p / len(ok_all_p))),
        "pad_short_vs_long_p": float(p_len_p),
        "pad_frames_correct_vs_wrong_mw_p": float(mw_len_p),
    }

    # 7. Calibration & Lips Gate
    cal = {}
    for key, pdict in [("dup", dup_preds), ("pad", pad_preds)]:
        conf = np.concatenate([pdict[s]["conf"].to_numpy() for s in SEEDS])
        ok = np.concatenate([(pdict[s]["y_true"] == pdict[s]["y_pred"]).to_numpy() for s in SEEDS])
        _, u_p = stats.mannwhitneyu(conf[ok], conf[~ok], alternative="greater")
        cal[key] = {
            "conf_correct_mean": float(conf[ok].mean()),
            "conf_correct_median": float(np.median(conf[ok])),
            "conf_wrong_mean": float(conf[~ok].mean()),
            "conf_wrong_median": float(np.median(conf[~ok])),
            "mannwhitney_p": float(u_p),
            "ece_10bin": calc_ece(conf, ok, 10),
            "high_conf_gt90_acc": float(ok[conf >= 0.90].mean() * 100),
            "high_conf_gt90_cov": float((conf >= 0.90).mean() * 100),
        }
    report["calibration"] = cal

    best_dir = res_dir / best_dup_run
    pr_best = pd.read_csv(best_dir / "predictions.csv")
    gvals = []
    for f in range(5):
        gp = best_dir / "gates" / f"gate_fold{f}.npy"
        if gp.exists():
            g = np.load(gp)
            gvals.append(g.mean(axis=tuple(range(1, g.ndim))))
    if len(gvals) == 5:
        gv = np.concatenate(gvals)
        if len(gv) == len(pr_best):
            pr_best["lips_gate"] = gv
            g_cls = pr_best.groupby("y_true")["lips_gate"].agg(["mean", "std"]).reset_index()
            g_cls["kelas"] = [labels[int(i)] for i in g_cls["y_true"]]
            g_cls = g_cls.sort_values("mean", ascending=False)
            g_cls.round(4).to_csv(out_dir / f"lips_gate_per_class_{cat}.csv", index=False)
            g_ok = pr_best[pr_best["y_true"] == pr_best["y_pred"]]["lips_gate"]
            g_err = pr_best[pr_best["y_true"] != pr_best["y_pred"]]["lips_gate"]
            _, p_g = stats.mannwhitneyu(g_ok, g_err, alternative="two-sided")
            m_gc = g_cls.merge(cdf[["kelas", "dup_f1_mean"]], on="kelas", how="inner")
            report["lips_gate_best"] = {
                "run": best_dup_run,
                "overall_mean": float(gv.mean()), "overall_sd": float(gv.std()),
                "correct_mean": float(g_ok.mean()), "wrong_mean": float(g_err.mean()),
                "correct_vs_wrong_mw_p": float(p_g),
                "gate_vs_class_f1_spearman": spearman_boot_ci(m_gc["mean"], m_gc["dup_f1_mean"]),
                "top5": g_cls.head(5)[["kelas", "mean", "std"]].round(4).to_dict(orient="records"),
                "bottom5": g_cls.tail(5)[["kelas", "mean", "std"]].round(4).to_dict(orient="records"),
            }

    (out_dir / f"laporan_statistik_{cat}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Ringkasan konsol
    g5 = report["global_5seed"]
    ens = report["ensemble_5seed"]
    sa = report["signer_analysis"]
    fv = report["fold_variance"]
    print("\n" + "=" * 92)
    print(f"ANALISIS STATISTIK {BENCH[cat]['title']} (N={N}, 22 SIGNER, 5-SEED)")
    print("=" * 92)
    print(f"1. GLOBAL: Dup {g5['dup']['acc_mean']:.2f}±{g5['dup']['acc_sd']:.2f}% (CI95 [{g5['dup']['acc_ci95'][0]:.2f},{g5['dup']['acc_ci95'][1]:.2f}]) vs Pad {g5['pad']['acc_mean']:.2f}±{g5['pad']['acc_sd']:.2f}%")
    print(f"   Paired 5-seed  : Δ={g5['paired_5seed']['delta_acc']:+.2f} pp (d={g5['paired_5seed']['cohens_d_acc']:+.2f}, t-p={g5['paired_5seed']['ttest_acc_p']:.4f}, W-p={g5['paired_5seed']['wilcoxon_acc_p']:.4f})")
    print(f"   Paired 25-fold : Δ={g5['paired_25fold']['delta_acc_mean']:+.2f}±{g5['paired_25fold']['delta_acc_sd']:.2f} pp (Dup menang {g5['paired_25fold']['dup_wins']}/25, t-p={g5['paired_25fold']['ttest_p']:.4f}, W-p={g5['paired_25fold']['wilcoxon_p']:.4f})")
    print(f"   vs Ho 2025 ({ho25:.2f}%): Dup {g5['dup']['vs_ho2025']['delta']:+.2f} pp (t={g5['dup']['vs_ho2025']['t']:.2f}, p={g5['dup']['vs_ho2025']['p']:.4e}) | Pad {g5['pad']['vs_ho2025']['delta']:+.2f} pp (p={g5['pad']['vs_ho2025']['p']:.4e})")
    if ho26 is not None:
        print(f"   vs Ho 2026 ({ho26:.2f}%): Dup {g5['dup']['vs_ho2026']['delta']:+.2f} pp (t={g5['dup']['vs_ho2026']['t']:.2f}, p={g5['dup']['vs_ho2026']['p']:.4f}) | Pad {g5['pad']['vs_ho2026']['delta']:+.2f} pp (p={g5['pad']['vs_ho2026']['p']:.4f})")
    print(f"2. ENSEMBLE 5-SEED: Dup {ens['dup_mv_acc']:.2f}% (F1 {ens['dup_mv_f1']:.2f}%) | Pad {ens['pad_mv_acc']:.2f}% | 10-run {ens['combined_10run_acc']:.2f}% | McNemar MV p={ens['mcnemar_mv_p']:.4f}")
    print(f"3. FOLD VARIANCE: Kruskal-Wallis Dup H={fv['dup_kruskal_H']:.2f} (p={fv['dup_kruskal_p']:.4f}) | Pad H={fv['pad_kruskal_H']:.2f} (p={fv['pad_kruskal_p']:.4f})")
    print(fold_summary.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"4. 22 SIGNER: Dup {sa['dup_min']:.2f}%–{sa['dup_max']:.2f}% (IQR {sa['dup_iqr']:.2f}) | Paired 22 signer Δ={sa['paired_22signer_delta']:+.2f} pp (Dup menang {sa['paired_22signer_dup_wins']}/22, t-p={sa['paired_22signer_ttest_p']:.4f})")
    print(corr_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("   3 Signer Tersulit:", sa["hardest_5_signers"][:3])
    print(f"5. TOP-5 ERROR PAIRS ({report['confusion']['top5_cum_pct_dup']:.1f}% dari {tot_d} error 5-seed):")
    print(pair_df.head(6)[["pair", "total_5seed_dup", "pct_all_err_dup", "i_to_j_dup", "j_to_i_dup"]].to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"6. BIN PANJANG VIDEO (Chi2 N<30 vs N>=30: Dup p={p_len_d:.2e}, Pad p={p_len_p:.2e}):")
    print(bdf.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    c_d = cal["dup"]
    print(f"7. KALIBRASI DUP: Benar={c_d['conf_correct_mean']:.3f} vs Salah={c_d['conf_wrong_mean']:.3f} | ECE={c_d['ece_10bin']:.4f} | Conf>=0.90: Acc={c_d['high_conf_gt90_acc']:.2f}% (cov={c_d['high_conf_gt90_cov']:.1f}%)")
    if "lips_gate_best" in report:
        lg = report["lips_gate_best"]
        print(f"   LIPS GATE ({lg['run']}): mean={lg['overall_mean']:.4f}±{lg['overall_sd']:.4f} | Top3={lg['top5'][:3]} | Bot3={lg['bottom5'][-3:]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", required=True, choices=["alphabet", "number", "affix"])
    args = ap.parse_args()
    analyze_category(args.category)


if __name__ == "__main__":
    main()
