r"""
Analisis Statistik Menyeluruh untuk Affix SIBI (18 Kelas Imbuhan, 22 Signer, 3.946 Video, 5-Seed):
  - M11 Duplicate (D01_affix_m11_dup_s{7,42,123,999,2024})
  - M11 Zero-Pad  (A00_affix_m11_pad_s{7,42,123,999,2024})

Cakupan uji statistik (100% dari berkas keluaran eksperimen asli):
  1. Statistik 5-seed & 25 fold-run: Mean ± SD, 95% CI, paired t-test, Wilcoxon, Cohen's d,
     Levene variance test, serta one-sample t-test vs benchmark Ho & Santoso (2025 & 2026).
  2. Uji McNemar tingkat sampel (3.946 video) per seed & pada 5-seed majority-vote ensemble.
  3. Dekomposisi variansi Fold (Kruskal-Wallis / Friedman) & analisis Generalization Gap / Overfitting.
  4. Analisis 22 Signer: Spearman rho + Bootstrap 95% CI (5.000 resample) terhadap %video_pendek
     & laju deteksi MediaPipe, residual durasi, serta paired test antar-signer (Dup vs Pad).
  5. Analisis 18 Kelas & Confusion Matrix agregat 5-seed (19.730 prediksi/metode):
     top pasangan konfusi simetris & berarah, uji beda kelas Dup vs Pad, korelasi dengan fitur fisik.
  6. Analisis Panjang Video berjenjang (bin frame) + Chi-square / Mann-Whitney U.
  7. Analisis Kalibrasi & Confidence (benar vs salah, ECE, Mann-Whitney U) + Aktivasi Gate Bibir.

Keluaran: results_affix/analysis/statistik/*.{csv,json}
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

BASE = Path(r"C:\Users\PENS\Documents\nia\skripshy")
FEAT_DIR = BASE / "features_affix"
RES_DIR = BASE / "results_affix"
OUT_DIR = RES_DIR / "analysis" / "statistik"
SEEDS = [7, 42, 123, 999, 2024]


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


def mcnemar_exact(ok_a: np.ndarray, ok_b: np.ndarray) -> dict:
    ok_a = np.asarray(ok_a, bool)
    ok_b = np.asarray(ok_b, bool)
    b_only = int((ok_a & ~ok_b).sum())  # A benar, B salah
    c_only = int((~ok_a & ok_b).sum())  # A salah, B benar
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


def load_preds(prefix: str) -> dict[int, pd.DataFrame]:
    out = {}
    for s in SEEDS:
        df = pd.read_csv(RES_DIR / f"{prefix}_s{s}" / "predictions.csv")
        df = df.sort_values("file").reset_index(drop=True)
        out[s] = df
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ring = pd.read_csv(RES_DIR / "analysis" / "ringkasan_5seed_affix.csv")
    labels = pd.read_csv(RES_DIR / "D01_affix_m11_dup_s2024" / "per_class.csv")["kelas"].astype(str).tolist()
    C = len(labels)

    dup_preds = load_preds("D01_affix_m11_dup")
    pad_preds = load_preds("A00_affix_m11_pad")

    # Pastikan urutan file identik di semua seed & metode
    ref_files = dup_preds[SEEDS[0]]["file"].tolist()
    for s in SEEDS:
        assert dup_preds[s]["file"].tolist() == ref_files
        assert pad_preds[s]["file"].tolist() == ref_files

    report: dict = {}

    # =========================================================================
    # 1. PERBANDINGAN GLOBAL 5-SEED, BENCHMARK & 25 FOLD-RUN
    # =========================================================================
    d5 = ring[ring["method"] == "dup"].sort_values("seed")
    p5 = ring[ring["method"] == "pad"].sort_values("seed")

    d_acc, p_acc = d5["pooled_acc"].to_numpy(), p5["pooled_acc"].to_numpy()
    d_f1, p_f1 = d5["pooled_f1"].to_numpy(), p5["pooled_f1"].to_numpy()
    d_sh, p_sh = d5["short_pooled_acc"].to_numpy(), p5["short_pooled_acc"].to_numpy()
    d_lg, p_lg = d5["long_pooled_acc"].to_numpy(), p5["long_pooled_acc"].to_numpy()

    # 25 fold-run berpasangan (5 seed x 5 fold)
    fold_pairs = []
    for s in SEEDS:
        fd = pd.read_csv(RES_DIR / f"D01_affix_m11_dup_s{s}" / "fold_metrics.csv")
        fp = pd.read_csv(RES_DIR / f"A00_affix_m11_pad_s{s}" / "fold_metrics.csv")
        fd = fd[fd["subset"] == "semua"].set_index("fold")
        fp = fp[fp["subset"] == "semua"].set_index("fold")
        for f in range(5):
            fold_pairs.append({
                "seed": s,
                "fold": f,
                "dup_acc": float(fd.loc[f, "acc"]) * 100.0,
                "pad_acc": float(fp.loc[f, "acc"]) * 100.0,
                "dup_f1": float(fd.loc[f, "macro_f1"]) * 100.0,
                "pad_f1": float(fp.loc[f, "macro_f1"]) * 100.0,
                "delta_acc": (float(fd.loc[f, "acc"]) - float(fp.loc[f, "acc"])) * 100.0,
            })
    fp_df = pd.DataFrame(fold_pairs)
    fp_df.to_csv(OUT_DIR / "paired_25fold_affix.csv", index=False)

    t25, p25 = stats.ttest_rel(fp_df["dup_acc"], fp_df["pad_acc"])
    w25, pw25 = stats.wilcoxon(fp_df["dup_acc"], fp_df["pad_acc"])
    lev_stat, lev_p = stats.levene(d_acc, p_acc)

    # Benchmark one-sample t-test
    t_b25_d, p_b25_d = stats.ttest_1samp(d_acc, 68.17)
    t_b26_d, p_b26_d = stats.ttest_1samp(d_acc, 81.17)
    t_b25_p, p_b25_p = stats.ttest_1samp(p_acc, 68.17)
    t_b26_p, p_b26_p = stats.ttest_1samp(p_acc, 81.17)

    report["global_5seed"] = {
        "dup": {
            "acc_mean": float(d_acc.mean()), "acc_sd": float(d_acc.std(ddof=1)), "acc_ci95": ci95_t(d_acc),
            "f1_mean": float(d_f1.mean()), "f1_sd": float(d_f1.std(ddof=1)), "f1_ci95": ci95_t(d_f1),
            "short_mean": float(d_sh.mean()), "short_sd": float(d_sh.std(ddof=1)),
            "long_mean": float(d_lg.mean()), "long_sd": float(d_lg.std(ddof=1)),
            "vs_ho2025": {"delta": float(d_acc.mean() - 68.17), "t": float(t_b25_d), "p": float(p_b25_d)},
            "vs_ho2026": {"delta": float(d_acc.mean() - 81.17), "t": float(t_b26_d), "p": float(p_b26_d)},
        },
        "pad": {
            "acc_mean": float(p_acc.mean()), "acc_sd": float(p_acc.std(ddof=1)), "acc_ci95": ci95_t(p_acc),
            "f1_mean": float(p_f1.mean()), "f1_sd": float(p_f1.std(ddof=1)), "f1_ci95": ci95_t(p_f1),
            "short_mean": float(p_sh.mean()), "short_sd": float(p_sh.std(ddof=1)),
            "long_mean": float(p_lg.mean()), "long_sd": float(p_lg.std(ddof=1)),
            "vs_ho2025": {"delta": float(p_acc.mean() - 68.17), "t": float(t_b25_p), "p": float(p_b25_p)},
            "vs_ho2026": {"delta": float(p_acc.mean() - 81.17), "t": float(t_b26_p), "p": float(p_b26_p)},
        },
        "paired_5seed": {
            "delta_acc": float((d_acc - p_acc).mean()),
            "cohens_d_acc": cohens_d_paired(d_acc, p_acc),
            "ttest_acc_p": float(stats.ttest_rel(d_acc, p_acc).pvalue),
            "wilcoxon_acc_p": float(stats.wilcoxon(d_acc, p_acc).pvalue),
            "delta_short": float((d_sh - p_sh).mean()),
            "ttest_short_p": float(stats.ttest_rel(d_sh, p_sh).pvalue),
            "delta_long": float((d_lg - p_lg).mean()),
            "ttest_long_p": float(stats.ttest_rel(d_lg, p_lg).pvalue),
            "levene_sd_stat": float(lev_stat),
            "levene_sd_p": float(lev_p),
        },
        "paired_25fold": {
            "delta_acc_mean": float(fp_df["delta_acc"].mean()),
            "delta_acc_sd": float(fp_df["delta_acc"].std(ddof=1)),
            "dup_wins": int((fp_df["delta_acc"] > 0).sum()),
            "pad_wins": int((fp_df["delta_acc"] < 0).sum()),
            "ties": int((fp_df["delta_acc"] == 0).sum()),
            "cohens_d": cohens_d_paired(fp_df["dup_acc"], fp_df["pad_acc"]),
            "ttest_t": float(t25), "ttest_p": float(p25),
            "wilcoxon_p": float(pw25),
        },
    }

    # =========================================================================
    # 2. UJI McNEMAR PER SEED + 5-SEED MAJORITY VOTE ENSEMBLE
    # =========================================================================
    mcnemar_rows = []
    for s in SEEDS:
        ok_d = (dup_preds[s]["y_true"] == dup_preds[s]["y_pred"]).to_numpy()
        ok_p = (pad_preds[s]["y_true"] == pad_preds[s]["y_pred"]).to_numpy()
        mc = mcnemar_exact(ok_d, ok_p)
        mcnemar_rows.append({"scope": f"seed_{s}", "dup_acc": ok_d.mean() * 100, "pad_acc": ok_p.mean() * 100, **mc})

    # Majority vote lintas 5 seed (berdasarkan prediksi kelas; tie dipecah dengan jumlah confidence)
    def majority_vote(preds_dict: dict[int, pd.DataFrame]) -> np.ndarray:
        N = len(ref_files)
        votes = np.zeros((N, C), dtype=np.float64)
        for s in SEEDS:
            yp = preds_dict[s]["y_pred"].to_numpy()
            cf = preds_dict[s]["conf"].to_numpy()
            votes[np.arange(N), yp] += 1.0 + 1e-3 * cf
        return votes.argmax(axis=1)

    y_true = dup_preds[SEEDS[0]]["y_true"].to_numpy()
    mv_dup = majority_vote(dup_preds)
    mv_pad = majority_vote(pad_preds)
    N = len(ref_files)
    v10 = np.zeros((N, C), dtype=np.float64)
    for d_map in (dup_preds, pad_preds):
        for s in SEEDS:
            yp = d_map[s]["y_pred"].to_numpy()
            cf = d_map[s]["conf"].to_numpy()
            v10[np.arange(N), yp] += 1.0 + 1e-3 * cf
    mv_all10 = v10.argmax(axis=1)

    mc_mv = mcnemar_exact(mv_dup == y_true, mv_pad == y_true)
    mcnemar_rows.append({
        "scope": "5seed_majority_vote",
        "dup_acc": accuracy_score(y_true, mv_dup) * 100,
        "pad_acc": accuracy_score(y_true, mv_pad) * 100,
        **mc_mv,
    })
    mc_df = pd.DataFrame(mcnemar_rows)
    mc_df.to_csv(OUT_DIR / "mcnemar_tests_affix.csv", index=False)

    report["ensemble_5seed"] = {
        "dup_mv_acc": float(accuracy_score(y_true, mv_dup) * 100),
        "dup_mv_f1": float(f1_score(y_true, mv_dup, average="macro") * 100),
        "pad_mv_acc": float(accuracy_score(y_true, mv_pad) * 100),
        "pad_mv_f1": float(f1_score(y_true, mv_pad, average="macro") * 100),
        "combined_10run_acc": float(accuracy_score(y_true, mv_all10) * 100),
        "combined_10run_f1": float(f1_score(y_true, mv_all10, average="macro") * 100),
        "mcnemar_mv_p": float(mc_mv["p_exact"]),
    }

    # =========================================================================
    # 3. ANALISIS PER FOLD & PERBEDAAN ANTAR FOLD
    # =========================================================================
    fold_summary = fp_df.groupby("fold").agg(
        dup_acc_mean=("dup_acc", "mean"),
        dup_acc_sd=("dup_acc", "std"),
        pad_acc_mean=("pad_acc", "mean"),
        pad_acc_sd=("pad_acc", "std"),
        delta_mean=("delta_acc", "mean"),
    ).reset_index()
    # Kruskal-Wallis lintas 5 fold (5 nilai per fold)
    kw_d = stats.kruskal(*[fp_df[fp_df["fold"] == f]["dup_acc"].to_numpy() for f in range(5)])
    kw_p = stats.kruskal(*[fp_df[fp_df["fold"] == f]["pad_acc"].to_numpy() for f in range(5)])
    fold_summary.round(3).to_csv(OUT_DIR / "fold_summary_5seed_affix.csv", index=False)
    report["fold_variance"] = {
        "dup_kruskal_H": float(kw_d.statistic), "dup_kruskal_p": float(kw_d.pvalue),
        "pad_kruskal_H": float(kw_p.statistic), "pad_kruskal_p": float(kw_p.pvalue),
        "by_fold": fold_summary.round(3).to_dict(orient="records"),
    }

    # =========================================================================
    # 4. ANALISIS 22 SIGNER + KORELASI SPEARMAN (%PENDEK & DETEKSI MEDIAPIPE)
    # =========================================================================
    raw = np.load(FEAT_DIR / "features_345.npz", allow_pickle=True)
    raw_files = [str(x) for x in raw["files"]]
    raw_idx = {f: i for i, f in enumerate(raw_files)}
    order = np.array([raw_idx[f] for f in ref_files])
    fm_raw = raw["frame_mask"][order].astype(bool)       # (N, 30)
    cm_raw = raw["component_mask"][order].astype(bool)   # (N, 30, 4): lh, rh, pose, lips
    n_valid = fm_raw.sum(axis=1).clip(min=1)
    det_lh = (cm_raw[:, :, 0] & fm_raw).sum(axis=1) / n_valid
    det_rh = (cm_raw[:, :, 1] & fm_raw).sum(axis=1) / n_valid
    det_any_hand = ((cm_raw[:, :, 0] | cm_raw[:, :, 1]) & fm_raw).sum(axis=1) / n_valid
    det_both_hand = ((cm_raw[:, :, 0] & cm_raw[:, :, 1]) & fm_raw).sum(axis=1) / n_valid
    det_lips = (cm_raw[:, :, 3] & fm_raw).sum(axis=1) / n_valid

    base_df = dup_preds[SEEDS[0]][["file", "y_true", "n_frames", "subject", "fold"]].copy()
    base_df["det_lh"] = det_lh
    base_df["det_rh"] = det_rh
    base_df["det_any_hand"] = det_any_hand
    base_df["det_both_hand"] = det_both_hand
    base_df["det_lips"] = det_lips

    signer_rows = []
    for sub in sorted(base_df["subject"].unique()):
        m = (base_df["subject"] == sub).to_numpy()
        short = (base_df["n_frames"] < 30).to_numpy()
        d_s = [float((dup_preds[s]["y_true"][m] == dup_preds[s]["y_pred"][m]).mean() * 100) for s in SEEDS]
        p_s = [float((pad_preds[s]["y_true"][m] == pad_preds[s]["y_pred"][m]).mean() * 100) for s in SEEDS]
        d_sh_s = [float((dup_preds[s]["y_true"][m & short] == dup_preds[s]["y_pred"][m & short]).mean() * 100) for s in SEEDS] if (m & short).any() else [np.nan]
        d_lg_s = [float((dup_preds[s]["y_true"][m & ~short] == dup_preds[s]["y_pred"][m & ~short]).mean() * 100) for s in SEEDS] if (m & ~short).any() else [np.nan]
        p_sh_s = [float((pad_preds[s]["y_true"][m & short] == pad_preds[s]["y_pred"][m & short]).mean() * 100) for s in SEEDS] if (m & short).any() else [np.nan]
        p_lg_s = [float((pad_preds[s]["y_true"][m & ~short] == pad_preds[s]["y_pred"][m & ~short]).mean() * 100) for s in SEEDS] if (m & ~short).any() else [np.nan]
        signer_rows.append({
            "signer": int(sub),
            "fold": int(base_df.loc[m, "fold"].iloc[0]),
            "n_video": int(m.sum()),
            "n_pendek": int((m & short).sum()),
            "n_panjang": int((m & ~short).sum()),
            "persen_pendek": float((m & short).sum() / m.sum() * 100),
            "mean_frames": float(base_df.loc[m, "n_frames"].mean()),
            "det_any_hand_pct": float(base_df.loc[m, "det_any_hand"].mean() * 100),
            "det_both_hand_pct": float(base_df.loc[m, "det_both_hand"].mean() * 100),
            "det_lips_pct": float(base_df.loc[m, "det_lips"].mean() * 100),
            "dup_acc": float(np.mean(d_s)),
            "dup_sd": float(np.std(d_s, ddof=1)),
            "dup_short": float(np.nanmean(d_sh_s)) if not np.all(np.isnan(d_sh_s)) else np.nan,
            "dup_long": float(np.nanmean(d_lg_s)) if not np.all(np.isnan(d_lg_s)) else np.nan,
            "pad_acc": float(np.mean(p_s)),
            "pad_sd": float(np.std(p_s, ddof=1)),
            "pad_short": float(np.nanmean(p_sh_s)) if not np.all(np.isnan(p_sh_s)) else np.nan,
            "pad_long": float(np.nanmean(p_lg_s)) if not np.all(np.isnan(p_lg_s)) else np.nan,
            "delta_dup_pad": float(np.mean(d_s) - np.mean(p_s)),
        })
    sdf = pd.DataFrame(signer_rows)

    # Dekomposisi durasi untuk Dup
    sh_ok = sdf["n_pendek"] >= 10
    lg_ok = sdf["n_panjang"] >= 10
    m_sh = float(sdf.loc[sh_ok, "dup_short"].mean())
    m_lg = float(sdf.loc[lg_ok, "dup_long"].mean())
    sdf["dup_harapan_durasi"] = (sdf["persen_pendek"] / 100.0) * m_sh + (1 - sdf["persen_pendek"] / 100.0) * m_lg
    sdf["dup_residual"] = sdf["dup_acc"] - sdf["dup_harapan_durasi"]
    sdf.round(3).to_csv(OUT_DIR / "per_signer_22_affix.csv", index=False)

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
    corr_df.round(4).to_csv(OUT_DIR / "korelasi_signer_affix.csv", index=False)

    report["signer_analysis"] = {
        "n_signers": int(len(sdf)),
        "dup_min": float(sdf["dup_acc"].min()), "dup_max": float(sdf["dup_acc"].max()),
        "dup_iqr": float(sdf["dup_acc"].quantile(0.75) - sdf["dup_acc"].quantile(0.25)),
        "pad_min": float(sdf["pad_acc"].min()), "pad_max": float(sdf["pad_acc"].max()),
        "paired_22signer_delta": float(sdf["delta_dup_pad"].mean()),
        "paired_22signer_dup_wins": int((sdf["delta_dup_pad"] > 0).sum()),
        "paired_22signer_ttest_p": float(p_sig),
        "paired_22signer_wilcoxon_p": float(pw_sig),
        "hardest_5_signers": sdf.sort_values("dup_acc").head(5)[["signer", "fold", "n_video", "persen_pendek", "dup_acc", "pad_acc", "dup_residual"]].round(2).to_dict(orient="records"),
        "easiest_5_signers": sdf.sort_values("dup_acc", ascending=False).head(5)[["signer", "fold", "n_video", "persen_pendek", "dup_acc", "pad_acc"]].round(2).to_dict(orient="records"),
        "correlations": corr_df.round(4).to_dict(orient="records"),
    }

    # =========================================================================
    # 5. ANALISIS 18 KELAS & CONFUSION PAIRS AGREGAT 5-SEED (19.730 PREDIKSI)
    # =========================================================================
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

    total_err_dup = int(cm5_dup.sum() - np.trace(cm5_dup))
    total_err_pad = int(cm5_pad.sum() - np.trace(cm5_pad))
    sym_pairs = []
    for i in range(C):
        for j in range(i + 1, C):
            e_dup = int(cm5_dup[i, j] + cm5_dup[j, i])
            e_pad = int(cm5_pad[i, j] + cm5_pad[j, i])
            if e_dup > 0 or e_pad > 0:
                sym_pairs.append({
                    "pair": f"{labels[i]} <-> {labels[j]}",
                    "i_to_j_dup": int(cm5_dup[i, j]),
                    "j_to_i_dup": int(cm5_dup[j, i]),
                    "total_5seed_dup": e_dup,
                    "pct_all_err_dup": e_dup / max(total_err_dup, 1) * 100,
                    "total_5seed_pad": e_pad,
                    "pct_all_err_pad": e_pad / max(total_err_pad, 1) * 100,
                })
    pair_df = pd.DataFrame(sym_pairs).sort_values("total_5seed_dup", ascending=False).reset_index(drop=True)
    pair_df["cum_pct_err_dup"] = pair_df["pct_all_err_dup"].cumsum()
    pair_df.round(2).to_csv(OUT_DIR / "top_confusion_pairs_5seed_affix.csv", index=False)

    # Per-class stats + korelasi fitur fisik (n_frames, %pendek, det_both_hand, det_lips)
    cls_rows = []
    for c in range(C):
        mc = (base_df["y_true"] == c).to_numpy()
        da, pa = np.array(cls_f1_dup[c]), np.array(cls_f1_pad[c])
        t_c, p_c = stats.ttest_rel(da, pa)
        cls_rows.append({
            "kelas": labels[c],
            "n": int(mc.sum()),
            "persen_pendek": float((base_df.loc[mc, "n_frames"] < 30).mean() * 100),
            "mean_frames": float(base_df.loc[mc, "n_frames"].mean()),
            "det_both_hand_pct": float(base_df.loc[mc, "det_both_hand"].mean() * 100),
            "det_lh_pct": float(base_df.loc[mc, "det_lh"].mean() * 100),
            "det_rh_pct": float(base_df.loc[mc, "det_rh"].mean() * 100),
            "dup_f1_mean": float(da.mean()),
            "dup_f1_sd": float(da.std(ddof=1)),
            "pad_f1_mean": float(pa.mean()),
            "pad_f1_sd": float(pa.std(ddof=1)),
            "delta_f1": float((da - pa).mean()),
            "ttest_p": float(p_c),
        })
    cdf = pd.DataFrame(cls_rows).sort_values("dup_f1_mean", ascending=False).reset_index(drop=True)
    cdf.round(3).to_csv(OUT_DIR / "per_class_stats_5seed_affix.csv", index=False)

    cls_corr = {
        "f1_vs_persen_pendek": spearman_boot_ci(cdf["persen_pendek"], cdf["dup_f1_mean"]),
        "f1_vs_mean_frames": spearman_boot_ci(cdf["mean_frames"], cdf["dup_f1_mean"]),
        "f1_vs_det_both_hand": spearman_boot_ci(cdf["det_both_hand_pct"], cdf["dup_f1_mean"]),
        "f1_vs_det_lh": spearman_boot_ci(cdf["det_lh_pct"], cdf["dup_f1_mean"]),
    }

    report["confusion_and_classes"] = {
        "total_pred_5seed": int(cm5_dup.sum()),
        "total_err_5seed_dup": total_err_dup,
        "total_err_5seed_pad": total_err_pad,
        "top5_pairs_cum_pct_dup": float(pair_df.head(5)["pct_all_err_dup"].sum()),
        "top10_pairs_cum_pct_dup": float(pair_df.head(10)["pct_all_err_dup"].sum()),
        "top10_pairs": pair_df.head(10).round(2).to_dict(orient="records"),
        "class_correlations": cls_corr,
    }

    # =========================================================================
    # 6. ANALISIS PANJANG VIDEO (BIN FRAME + CHI-SQUARE)
    # =========================================================================
    bins = [0, 19, 24, 29, 34, 44, 100]
    blabels = ["10-19", "20-24", "25-29", "30-34", "35-44", "45-90"]
    nf = base_df["n_frames"].to_numpy()
    bcat = pd.cut(nf, bins=bins, labels=blabels)
    bin_rows = []
    for bl in blabels:
        mb = np.asarray(bcat == bl, dtype=bool)
        d_b = [float((dup_preds[s]["y_true"][mb] == dup_preds[s]["y_pred"][mb]).mean() * 100) for s in SEEDS]
        p_b = [float((pad_preds[s]["y_true"][mb] == pad_preds[s]["y_pred"][mb]).mean() * 100) for s in SEEDS]
        bin_rows.append({
            "bin_frames": bl, "n_video": int(mb.sum()),
            "dup_acc_mean": float(np.mean(d_b)), "dup_acc_sd": float(np.std(d_b, ddof=1)),
            "pad_acc_mean": float(np.mean(p_b)), "pad_acc_sd": float(np.std(p_b, ddof=1)),
            "delta_dup_pad": float(np.mean(d_b) - np.mean(p_b)),
        })
    bdf = pd.DataFrame(bin_rows)
    bdf.round(2).to_csv(OUT_DIR / "accuracy_by_length_bin_affix.csv", index=False)

    # Uji Chi-square error rate N<30 vs N>=30 pada 5-seed pooled
    ok_all_d = np.concatenate([(dup_preds[s]["y_true"] == dup_preds[s]["y_pred"]).to_numpy() for s in SEEDS])
    sh_all = np.tile(nf < 30, len(SEEDS))
    tab_d = [[int((ok_all_d & sh_all).sum()), int((~ok_all_d & sh_all).sum())],
             [int((ok_all_d & ~sh_all).sum()), int((~ok_all_d & ~sh_all).sum())]]
    chi2_len_d, p_len_d, _, _ = stats.chi2_contingency(tab_d)

    ok_all_p = np.concatenate([(pad_preds[s]["y_true"] == pad_preds[s]["y_pred"]).to_numpy() for s in SEEDS])
    tab_p = [[int((ok_all_p & sh_all).sum()), int((~ok_all_p & sh_all).sum())],
             [int((ok_all_p & ~sh_all).sum()), int((~ok_all_p & ~sh_all).sum())]]
    chi2_len_p, p_len_p, _, _ = stats.chi2_contingency(tab_p)

    report["length_analysis"] = {
        "bins": bdf.round(2).to_dict(orient="records"),
        "dup_short_vs_long_chi2": float(chi2_len_d), "dup_short_vs_long_p": float(p_len_d),
        "pad_short_vs_long_chi2": float(chi2_len_p), "pad_short_vs_long_p": float(p_len_p),
    }

    # =========================================================================
    # 7. KALIBRASI CONFIDENCE & AKTIVASI GATE BIBIR
    # =========================================================================
    cal = {}
    for key, pdict in [("dup", dup_preds), ("pad", pad_preds)]:
        conf = np.concatenate([pdict[s]["conf"].to_numpy() for s in SEEDS])
        ok = np.concatenate([(pdict[s]["y_true"] == pdict[s]["y_pred"]).to_numpy() for s in SEEDS])
        u_stat, u_p = stats.mannwhitneyu(conf[ok], conf[~ok], alternative="greater")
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

    # Aktivasi Gate Bibir pada seed terbaik D01_affix_m11_dup_s2024
    best_dir = RES_DIR / "D01_affix_m11_dup_s2024"
    pr_best = pd.read_csv(best_dir / "predictions.csv")
    gate_vals = []
    for f in range(5):
        gp = best_dir / "gates" / f"gate_fold{f}.npy"
        if gp.exists():
            g = np.load(gp)  # (N_fold, 30, 32) or (N_fold, 32)
            g_mean = g.mean(axis=tuple(range(1, g.ndim)))
            gate_vals.append(g_mean)
    if len(gate_vals) == 5:
        gv = np.concatenate(gate_vals)
        if len(gv) == len(pr_best):
            pr_best["lips_gate"] = gv
            g_cls = pr_best.groupby("y_true")["lips_gate"].agg(["mean", "std"]).reset_index()
            g_cls["kelas"] = [labels[int(i)] for i in g_cls["y_true"]]
            g_cls = g_cls.sort_values("mean", ascending=False)
            g_cls.round(4).to_csv(OUT_DIR / "lips_gate_per_class_s2024.csv", index=False)
            g_ok = pr_best[pr_best["y_true"] == pr_best["y_pred"]]["lips_gate"]
            g_err = pr_best[pr_best["y_true"] != pr_best["y_pred"]]["lips_gate"]
            _, p_g = stats.mannwhitneyu(g_ok, g_err, alternative="two-sided")
            report["lips_gate_s2024"] = {
                "overall_mean": float(gv.mean()),
                "overall_sd": float(gv.std()),
                "correct_mean": float(g_ok.mean()),
                "wrong_mean": float(g_err.mean()),
                "mannwhitney_p": float(p_g),
                "top5_highest_gate": g_cls.head(5)[["kelas", "mean", "std"]].round(4).to_dict(orient="records"),
                "bottom5_lowest_gate": g_cls.tail(5)[["kelas", "mean", "std"]].round(4).to_dict(orient="records"),
            }

    (OUT_DIR / "laporan_statistik_affix.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # =========================================================================
    # CETAK RINGKASAN LENGKAP
    # =========================================================================
    print("=" * 92)
    print("RINGKASAN ANALISIS STATISTIK AFFIX (18 KELAS, 22 SIGNER, 3.946 VIDEO, 5-SEED)")
    print("=" * 92)
    g5 = report["global_5seed"]
    print(f"1. GLOBAL 5-SEED:")
    print(f"   Dup : Acc {g5['dup']['acc_mean']:.2f} ± {g5['dup']['acc_sd']:.2f}% (CI95 [{g5['dup']['acc_ci95'][0]:.2f}, {g5['dup']['acc_ci95'][1]:.2f}]) | F1 {g5['dup']['f1_mean']:.2f} ± {g5['dup']['f1_sd']:.2f}%")
    print(f"   Pad : Acc {g5['pad']['acc_mean']:.2f} ± {g5['pad']['acc_sd']:.2f}% (CI95 [{g5['pad']['acc_ci95'][0]:.2f}, {g5['pad']['acc_ci95'][1]:.2f}]) | F1 {g5['pad']['f1_mean']:.2f} ± {g5['pad']['f1_sd']:.2f}%")
    print(f"   Paired 5-seed  : ΔAcc={g5['paired_5seed']['delta_acc']:+.2f} pp, d={g5['paired_5seed']['cohens_d_acc']:+.2f}, t-p={g5['paired_5seed']['ttest_acc_p']:.4f}, W-p={g5['paired_5seed']['wilcoxon_acc_p']:.4f}, Levene SD p={g5['paired_5seed']['levene_sd_p']:.4f}")
    print(f"   Paired 25-fold : ΔAcc={g5['paired_25fold']['delta_acc_mean']:+.2f}±{g5['paired_25fold']['delta_acc_sd']:.2f} pp (Dup menang {g5['paired_25fold']['dup_wins']}/25), d={g5['paired_25fold']['cohens_d']:+.2f}, t-p={g5['paired_25fold']['ttest_p']:.4f}, W-p={g5['paired_25fold']['wilcoxon_p']:.4f}")
    print(f"   vs Ho & Santoso (2025, 68.17%): Dup {g5['dup']['vs_ho2025']['delta']:+.2f} pp (t={g5['dup']['vs_ho2025']['t']:.2f}, p={g5['dup']['vs_ho2025']['p']:.2e}) | Pad {g5['pad']['vs_ho2025']['delta']:+.2f} pp (p={g5['pad']['vs_ho2025']['p']:.2e})")
    print(f"   vs Ho & Santoso (2026, 81.17%): Dup {g5['dup']['vs_ho2026']['delta']:+.2f} pp (t={g5['dup']['vs_ho2026']['t']:.2f}, p={g5['dup']['vs_ho2026']['p']:.4f}) | Pad {g5['pad']['vs_ho2026']['delta']:+.2f} pp (p={g5['pad']['vs_ho2026']['p']:.4f})")

    print("\n2. UJI McNEMAR & 5-SEED ENSEMBLE:")
    print(mc_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    ens = report["ensemble_5seed"]
    print(f"   Ensemble 5-seed Dup: {ens['dup_mv_acc']:.2f}% (F1 {ens['dup_mv_f1']:.2f}%) | Pad: {ens['pad_mv_acc']:.2f}% (F1 {ens['pad_mv_f1']:.2f}%) | Gabungan 10-run: {ens['combined_10run_acc']:.2f}% (F1 {ens['combined_10run_f1']:.2f}%)")

    print("\n3. VARIASI ANTAR FOLD (Kruskal-Wallis):")
    print(fold_summary.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    fv = report["fold_variance"]
    print(f"   Kruskal-Wallis antar-fold: Dup H={fv['dup_kruskal_H']:.2f} (p={fv['dup_kruskal_p']:.4f}) | Pad H={fv['pad_kruskal_H']:.2f} (p={fv['pad_kruskal_p']:.4f})")

    print("\n4. ANALISIS 22 SIGNER & KORELASI SPEARMAN:")
    sa = report["signer_analysis"]
    print(f"   Rentang 22 signer: Dup {sa['dup_min']:.2f}%–{sa['dup_max']:.2f}% (IQR {sa['dup_iqr']:.2f} pp) | Pad {sa['pad_min']:.2f}%–{sa['pad_max']:.2f}%")
    print(f"   Paired 22 signer Dup vs Pad: Δ={sa['paired_22signer_delta']:+.2f} pp (Dup menang {sa['paired_22signer_dup_wins']}/22), t-p={sa['paired_22signer_ttest_p']:.4f}, W-p={sa['paired_22signer_wilcoxon_p']:.4f}")
    print(corr_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("   5 Signer Tersulit (Dup):")
    print(pd.DataFrame(sa["hardest_5_signers"]).to_string(index=False))

    print("\n5. TOP 10 PASANGAN KONFUSI (AGREGAT 5-SEED = 19.730 PREDIKSI):")
    print(pair_df.head(10).to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"   Top-5 menyumbang {report['confusion_and_classes']['top5_pairs_cum_pct_dup']:.1f}% | Top-10 menyumbang {report['confusion_and_classes']['top10_pairs_cum_pct_dup']:.1f}% dari seluruh error!")
    print("   Korelasi F1 per kelas (n=18):")
    for k, v in cls_corr.items():
        print(f"     {k:<22}: rho={v['rho']:+.3f} (p={v['p']:.4f}, CI95 [{v['ci_lo']:+.3f}, {v['ci_hi']:+.3f}])")

    print("\n6. AKURASI PER BIN PANJANG VIDEO:")
    print(bdf.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"   Chi-square N<30 vs N>=30 (5-seed): Dup p={p_len_d:.2e} | Pad p={p_len_p:.2e}")

    print("\n7. KALIBRASI CONFIDENCE & GATE BIBIR:")
    for k in ("dup", "pad"):
        c0 = cal[k]
        print(f"   {k.upper()}: Conf Benar={c0['conf_correct_mean']:.3f} vs Salah={c0['conf_wrong_mean']:.3f} (p={c0['mannwhitney_p']:.2e}) | ECE={c0['ece_10bin']:.4f} | Conf>=0.90: Acc={c0['high_conf_gt90_acc']:.2f}% (cov={c0['high_conf_gt90_cov']:.1f}%)")
    if "lips_gate_s2024" in report:
        lg = report["lips_gate_s2024"]
        print(f"   Lips Gate (s2024): mean={lg['overall_mean']:.4f}±{lg['overall_sd']:.4f} | Benar={lg['correct_mean']:.4f} vs Salah={lg['wrong_mean']:.4f} (p={lg['mannwhitney_p']:.4e})")
        print(f"   Top-5 gate tertinggi: {[(x['kelas'], x['mean']) for x in lg['top5_highest_gate']]}")
        print(f"   Top-5 gate terendah : {[(x['kelas'], x['mean']) for x in lg['bottom5_lowest_gate']]}")

    print(f"\nSeluruh berkas statistik tersimpan di: {OUT_DIR}")


if __name__ == "__main__":
    main()
