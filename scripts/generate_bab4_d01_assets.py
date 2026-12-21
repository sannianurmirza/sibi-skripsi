"""
Menghitung seluruh statistik 5-seed & menghasilkan 9 grafik 300 DPI asli untuk
BAB IV versi Model Utama D01_m11_dup (M11 + Duplicate N<30).

Output:
  - results/analysis/bab4_d01/d01_stats.json
  - results/analysis/bab4_d01/charts/fig4_2..fig4_11 (*.png, 300 dpi)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

BASE = Path(r"C:\Users\PENS\Documents\nia\skripshy")
RESULTS = BASE / "results"
OUT = RESULTS / "analysis" / "bab4_d01"
CHARTS = OUT / "charts"

D01_RUNS = [
    ("D01_m11_dup", 42),
    ("D01_m11_dup_s7", 7),
    ("D01_m11_dup_s123", 123),
    ("D01_m11_dup_s2024", 2024),
    ("D01_m11_dup_s99", 99),
]
H2_D01 = "H2_D01_m11_dup_s2024"
H_BASE = "H_01_main_model_lengkap"

plt.rcParams.update(
    {
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.4,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def load_labels() -> list[str]:
    return pd.read_csv(RESULTS / "D01_m11_dup" / "per_class.csv")["kelas"].astype(str).tolist()


def bootstrap_signer_diff(runs_a: list[str], runs_b: list[str], n_boot: int = 2000, seed: int = 42) -> dict:
    """Bootstrap berpasangan per signer (matched seeds) antara grup runs_a dan runs_b."""
    assert len(runs_a) == len(runs_b)
    rng = np.random.default_rng(seed)
    # Kumpulkan akurasi per signer & per fold rata-rata lintas seed cocok
    df_a_list = [pd.read_csv(RESULTS / r / "predictions.csv") for r in runs_a]
    df_b_list = [pd.read_csv(RESULTS / r / "predictions.csv") for r in runs_b]
    subjects = sorted(df_a_list[0]["subject"].unique().tolist())

    # Per signer: total benar / total sampel lintas seed
    s_n, s_ca, s_cb = [], [], []
    for s in subjects:
        ca = sum(int((d.loc[d["subject"] == s, "y_true"] == d.loc[d["subject"] == s, "y_pred"]).sum()) for d in df_a_list)
        cb = sum(int((d.loc[d["subject"] == s, "y_true"] == d.loc[d["subject"] == s, "y_pred"]).sum()) for d in df_b_list)
        ns = sum(int((d["subject"] == s).sum()) for d in df_a_list)
        s_n.append(ns)
        s_ca.append(ca)
        s_cb.append(cb)
    s_n = np.array(s_n, dtype=float)
    s_ca = np.array(s_ca, dtype=float)
    s_cb = np.array(s_cb, dtype=float)

    diff_obs = 100.0 * (s_ca.sum() - s_cb.sum()) / s_n.sum()
    idx = rng.integers(0, len(subjects), size=(n_boot, len(subjects)))
    diffs = 100.0 * (s_ca[idx].sum(axis=1) - s_cb[idx].sum(axis=1)) / s_n[idx].sum(axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])

    fold_pos = 0
    for f in range(5):
        fa = np.mean([accuracy_score(d.loc[d["fold"] == f, "y_true"], d.loc[d["fold"] == f, "y_pred"]) for d in df_a_list])
        fb = np.mean([accuracy_score(d.loc[d["fold"] == f, "y_true"], d.loc[d["fold"] == f, "y_pred"]) for d in df_b_list])
        if fa > fb:
            fold_pos += 1
    return {
        "diff": round(float(diff_obs), 2),
        "ci_lo": round(float(lo), 2),
        "ci_hi": round(float(hi), 2),
        "fold_pos": int(fold_pos),
    }


def compute_all_stats(labels: list[str]) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    C = len(labels)
    preds_by_seed = {}
    fold_rows = []
    seed_global_rows = []
    per_class_seed = []
    per_class_short_seed = []
    per_class_long_seed = []
    cm_tot = np.zeros((C, C), dtype=np.int64)

    for rname, seed in D01_RUNS:
        pr = pd.read_csv(RESULTS / rname / "predictions.csv")
        preds_by_seed[seed] = pr
        yt, yp, nf = pr["y_true"].to_numpy(), pr["y_pred"].to_numpy(), pr["n_frames"].to_numpy()
        cm = confusion_matrix(yt, yp, labels=list(range(C)))
        cm_tot += cm

        # Pooled metrics
        acc_p = accuracy_score(yt, yp) * 100.0
        mp, mr, mf1, _ = precision_recall_fscore_support(yt, yp, labels=list(range(C)), average="macro", zero_division=0)
        _, _, wf1, _ = precision_recall_fscore_support(yt, yp, labels=list(range(C)), average="weighted", zero_division=0)

        # Specificity per class
        specs = []
        for c in range(C):
            tp = cm[c, c]
            fp = cm[:, c].sum() - tp
            fn = cm[c, :].sum() - tp
            tn = cm.sum() - tp - fp - fn
            specs.append(100.0 * tn / max(tn + fp, 1))

        # Subsets N<30 & N>=30
        m_s = nf < 30
        m_l = ~m_s
        acc_s = accuracy_score(yt[m_s], yp[m_s]) * 100.0
        acc_l = accuracy_score(yt[m_l], yp[m_l]) * 100.0

        p_c, r_c, f_c, sup_c = precision_recall_fscore_support(yt, yp, labels=list(range(C)), zero_division=0)
        p_s, r_s, f_s, sup_s = precision_recall_fscore_support(yt[m_s], yp[m_s], labels=list(range(C)), zero_division=0)
        p_l, r_l, f_l, sup_l = precision_recall_fscore_support(yt[m_l], yp[m_l], labels=list(range(C)), zero_division=0)

        present_s = sup_s > 0
        present_l = sup_l > 0
        mf1_s = float(f_s[present_s].mean() * 100.0)
        wf1_s = float(np.average(f_s[present_s], weights=sup_s[present_s]) * 100.0)
        mf1_l = float(f_l[present_l].mean() * 100.0)
        wf1_l = float(np.average(f_l[present_l], weights=sup_l[present_l]) * 100.0)

        per_class_seed.append(np.stack([p_c, r_c, f_c], axis=0) * 100.0)
        per_class_short_seed.append(f_s * 100.0)
        per_class_long_seed.append(f_l * 100.0)

        # Per fold
        f_accs, f_f1s, f_accs_s, f_accs_l = [], [], [], []
        for f in range(5):
            pf = pr[pr["fold"] == f]
            fa = accuracy_score(pf["y_true"], pf["y_pred"]) * 100.0
            fmp, fmr, ff1, _ = precision_recall_fscore_support(
                pf["y_true"], pf["y_pred"], labels=list(range(C)), average="macro", zero_division=0
            )
            f_accs.append(fa)
            f_f1s.append(ff1 * 100.0)
            pfs = pf[pf["n_frames"] < 30]
            pfl = pf[pf["n_frames"] >= 30]
            f_accs_s.append(accuracy_score(pfs["y_true"], pfs["y_pred"]) * 100.0)
            f_accs_l.append(accuracy_score(pfl["y_true"], pfl["y_pred"]) * 100.0)
            fold_rows.append(
                {
                    "seed": seed,
                    "fold": f,
                    "n": len(pf),
                    "acc": fa,
                    "prec": fmp * 100.0,
                    "rec": fmr * 100.0,
                    "f1": ff1 * 100.0,
                }
            )

        seed_global_rows.append(
            {
                "run": rname,
                "seed": seed,
                "fold_acc_mean": float(np.mean(f_accs)),
                "fold_f1_mean": float(np.mean(f_f1s)),
                "pooled_acc": acc_p,
                "pooled_prec": mp * 100.0,
                "pooled_rec": mr * 100.0,
                "pooled_f1": mf1 * 100.0,
                "pooled_wf1": wf1 * 100.0,
                "spec_min": float(np.min(specs)),
                "spec_max": float(np.max(specs)),
                "short_pooled_acc": acc_s,
                "short_fold_acc": float(np.mean(f_accs_s)),
                "short_mf1": mf1_s,
                "short_wf1": wf1_s,
                "long_pooled_acc": acc_l,
                "long_fold_acc": float(np.mean(f_accs_l)),
                "long_mf1": mf1_l,
                "long_wf1": wf1_l,
            }
        )

    sg = pd.DataFrame(seed_global_rows)
    fr = pd.DataFrame(fold_rows)

    # Fold summary across 5 seeds
    fold_summary = (
        fr.groupby("fold")
        .agg(
            n=("n", "first"),
            acc_mean=("acc", "mean"),
            acc_sd=("acc", "std"),
            prec_mean=("prec", "mean"),
            prec_sd=("prec", "std"),
            rec_mean=("rec", "mean"),
            rec_sd=("rec", "std"),
            f1_mean=("f1", "mean"),
            f1_sd=("f1", "std"),
        )
        .reset_index()
    )

    # Per-class 5-seed summary
    arr_pc = np.stack(per_class_seed, axis=0)  # (5, 3, 29)
    arr_s = np.stack(per_class_short_seed, axis=0)  # (5, 29)
    arr_l = np.stack(per_class_long_seed, axis=0)  # (5, 29)
    pr0 = preds_by_seed[42]
    pc_rows = []
    for c, w in enumerate(labels):
        sup_all = int((pr0["y_true"] == c).sum())
        sup_short = int(((pr0["y_true"] == c) & (pr0["n_frames"] < 30)).sum())
        sup_long = int(((pr0["y_true"] == c) & (pr0["n_frames"] >= 30)).sum())
        pc_rows.append(
            {
                "no": c + 1,
                "kelas": w,
                "support": sup_all,
                "precision": round(float(arr_pc[:, 0, c].mean()), 2),
                "recall": round(float(arr_pc[:, 1, c].mean()), 2),
                "f1": round(float(arr_pc[:, 2, c].mean()), 2),
                "f1_sd": round(float(arr_pc[:, 2, c].std(ddof=1)), 2),
                "f1_short": round(float(arr_s[:, c].mean()), 2) if sup_short > 0 else None,
                "sup_short": sup_short,
                "f1_long": round(float(arr_l[:, c].mean()), 2) if sup_long > 0 else None,
                "sup_long": sup_long,
            }
        )
    pc_df = pd.DataFrame(pc_rows)

    # Top confusion pairs (5 seeds combined, normalized by row)
    pct_cm = 100.0 * cm_tot / np.maximum(cm_tot.sum(axis=1, keepdims=True), 1)
    conf_pairs = []
    for i in range(C):
        for j in range(C):
            if i != j and cm_tot[i, j] > 0:
                conf_pairs.append(
                    {
                        "true": labels[i],
                        "pred": labels[j],
                        "count_5seed": int(cm_tot[i, j]),
                        "pct": round(float(pct_cm[i, j]), 2),
                    }
                )
    conf_pairs.sort(key=lambda x: (-x["pct"], -x["count_5seed"]))

    # Per-signer stats across 5 seeds + Spearman + residual decomposition
    subjects = sorted(pr0["subject"].unique().tolist())
    signer_rows = []
    for s in subjects:
        accs_all, accs_s, accs_l = [], [], []
        n_tot = int((pr0["subject"] == s).sum())
        n_sh = int(((pr0["subject"] == s) & (pr0["n_frames"] < 30)).sum())
        pct_sh = 100.0 * n_sh / n_tot
        for _, pr in preds_by_seed.items():
            ps = pr[pr["subject"] == s]
            accs_all.append(accuracy_score(ps["y_true"], ps["y_pred"]) * 100.0)
            pss = ps[ps["n_frames"] < 30]
            psl = ps[ps["n_frames"] >= 30]
            accs_s.append(accuracy_score(pss["y_true"], pss["y_pred"]) * 100.0 if len(pss) else np.nan)
            accs_l.append(accuracy_score(psl["y_true"], psl["y_pred"]) * 100.0 if len(psl) else np.nan)
        signer_rows.append(
            {
                "subject": int(s),
                "n": n_tot,
                "n_short": n_sh,
                "pct_short": round(pct_sh, 2),
                "acc_all": float(np.mean(accs_all)),
                "acc_all_sd": float(np.std(accs_all, ddof=1)),
                "acc_short": float(np.nanmean(accs_s)),
                "acc_long": float(np.nanmean(accs_l)),
            }
        )
    signer_df = pd.DataFrame(signer_rows)

    # Spearman correlations + 5000 bootstrap CI
    rng = np.random.default_rng(42)
    spearman_res = {}
    for col in ["acc_all", "acc_short", "acc_long"]:
        sub = signer_df.dropna(subset=[col])
        x = sub["pct_short"].to_numpy()
        y = sub[col].to_numpy()
        rho, pval = spearmanr(x, y)
        boots = []
        for _ in range(5000):
            bi = rng.integers(0, len(x), size=len(x))
            r_b, _ = spearmanr(x[bi], y[bi])
            if not np.isnan(r_b):
                boots.append(r_b)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        spearman_res[col] = {
            "rho": round(float(rho), 3),
            "p": round(float(pval), 4),
            "ci_lo": round(float(lo), 3),
            "ci_hi": round(float(hi), 3),
        }

    # Duration residual decomposition
    mean_s_rate = float(signer_df["acc_short"].mean())
    mean_l_rate = float(signer_df["acc_long"].mean())
    p_s_prop = signer_df["pct_short"] / 100.0
    signer_df["expected_acc"] = p_s_prop * mean_s_rate + (1.0 - p_s_prop) * mean_l_rate
    signer_df["residual"] = signer_df["acc_all"] - signer_df["expected_acc"]

    # Bootstrap vs baselines
    boot_vs = {
        "01_main_model_lengkap": bootstrap_signer_diff(["D01_m11_dup"], ["01_main_model_lengkap"]),
        "B01_hands_meanpool": bootstrap_signer_diff(
            ["D01_m11_dup", "D01_m11_dup_s7", "D01_m11_dup_s123"],
            ["B01_hands_meanpool", "B01_hands_meanpool_s7", "B01_hands_meanpool_s123"],
        ),
        "02_tanpa_bibir": bootstrap_signer_diff(["D01_m11_dup"], ["02_tanpa_bibir"]),
        "03_hanya_tangan": bootstrap_signer_diff(["D01_m11_dup"], ["03_hanya_tangan"]),
    }

    # History stats (H2_D01_m11_dup_s2024)
    h2 = pd.read_csv(RESULTS / H2_D01 / "history.csv")
    h2["is_best"] = h2["is_best"].astype(str).str.lower().isin(["true", "1", "yes"])
    fm2 = pd.read_csv(RESULTS / H2_D01 / "fold_metrics.csv")
    fm2 = fm2[fm2["subset"] == "semua"].set_index("fold")
    h_rows = []
    for f in range(5):
        g = h2[h2["fold"] == f].sort_values("epoch")
        b = g[g["is_best"]].iloc[-1]
        last = g.iloc[-1]
        lrs = g["lr"].to_numpy()
        drops = [int(g["epoch"].iloc[i]) for i in range(1, len(lrs)) if lrs[i] < lrs[i - 1] * (1 - 1e-9)]
        h_rows.append(
            {
                "fold": f,
                "best_ep": int(b["epoch"]),
                "stop_ep": int(last["epoch"]),
                "n_lr_drops": len(drops),
                "first_drop": drops[0] if drops else None,
                "lr_final": float(lrs[-1]),
                "tr_loss_raw_b": float(b["train_loss_raw"]),
                "va_loss_b": float(b["val_loss"]),
                "va_loss_stop": float(last["val_loss"]),
                "vloss_drift": float(last["val_loss"] - b["val_loss"]),
                "tr_acc_b": float(b["train_acc"]) * 100.0,
                "va_acc_b": float(b["val_acc"]) * 100.0,
                "te_acc": float(fm2.loc[f, "acc"]) * 100.0,
            }
        )
    hdf = pd.DataFrame(h_rows)

    stats = {
        "global_5seed": {
            "fold_acc_mean": round(float(sg["fold_acc_mean"].mean()), 2),
            "fold_acc_sd_fold": round(float(fold_summary["acc_mean"].std(ddof=1)), 2),
            "fold_acc_sd_seed": round(float(sg["fold_acc_mean"].std(ddof=1)), 2),
            "fold_f1_mean": round(float(sg["fold_f1_mean"].mean()), 2),
            "fold_f1_sd_fold": round(float(fold_summary["f1_mean"].std(ddof=1)), 2),
            "fold_f1_sd_seed": round(float(sg["fold_f1_mean"].std(ddof=1)), 2),
            "pooled_acc_mean": round(float(sg["pooled_acc"].mean()), 2),
            "pooled_acc_sd": round(float(sg["pooled_acc"].std(ddof=1)), 2),
            "pooled_prec": round(float(sg["pooled_prec"].mean()), 2),
            "pooled_rec": round(float(sg["pooled_rec"].mean()), 2),
            "pooled_f1_mean": round(float(sg["pooled_f1"].mean()), 2),
            "pooled_f1_sd": round(float(sg["pooled_f1"].std(ddof=1)), 2),
            "pooled_wf1": round(float(sg["pooled_wf1"].mean()), 2),
            "spec_min": round(float(sg["spec_min"].min()), 2),
            "spec_max": round(float(sg["spec_max"].max()), 2),
            "best_seed_run": "D01_m11_dup_s2024",
            "best_seed_pooled_acc": round(float(sg.loc[sg["seed"] == 2024, "pooled_acc"].iloc[0]), 2),
            "best_seed_fold_acc": round(float(sg.loc[sg["seed"] == 2024, "fold_acc_mean"].iloc[0]), 2),
            "best_seed_pooled_f1": round(float(sg.loc[sg["seed"] == 2024, "pooled_f1"].iloc[0]), 2),
            "seed42_fold_acc": round(float(sg.loc[sg["seed"] == 42, "fold_acc_mean"].iloc[0]), 2),
            "seed42_pooled_acc": round(float(sg.loc[sg["seed"] == 42, "pooled_acc"].iloc[0]), 2),
        },
        "subsets_5seed": {
            "long_pooled_acc": round(float(sg["long_pooled_acc"].mean()), 2),
            "long_fold_acc": round(float(sg["long_fold_acc"].mean()), 2),
            "long_mf1": round(float(sg["long_mf1"].mean()), 2),
            "long_mf1_sd": round(float(sg["long_mf1"].std(ddof=1)), 2),
            "long_wf1": round(float(sg["long_wf1"].mean()), 2),
            "short_pooled_acc": round(float(sg["short_pooled_acc"].mean()), 2),
            "short_fold_acc": round(float(sg["short_fold_acc"].mean()), 2),
            "short_mf1": round(float(sg["short_mf1"].mean()), 2),
            "short_mf1_sd": round(float(sg["short_mf1"].std(ddof=1)), 2),
            "short_wf1": round(float(sg["short_wf1"].mean()), 2),
        },
        "per_fold": fold_summary.round(2).to_dict(orient="records"),
        "boot_vs_baselines": boot_vs,
        "history_s2024": {
            "per_fold": hdf.round(4).to_dict(orient="records"),
            "mean_tr_loss_raw_b": round(float(hdf["tr_loss_raw_b"].mean()), 4),
            "mean_va_loss_b": round(float(hdf["va_loss_b"].mean()), 4),
            "mean_vloss_drift": round(float(hdf["vloss_drift"].mean()), 4),
            "mean_tr_acc_b": round(float(hdf["tr_acc_b"].mean()), 2),
            "mean_va_acc_b": round(float(hdf["va_acc_b"].mean()), 2),
            "mean_te_acc": round(float(hdf["te_acc"].mean()), 2),
            "gap_tr_va": round(float((hdf["tr_acc_b"] - hdf["va_acc_b"]).mean()), 2),
            "gap_tr_va_min": round(float((hdf["tr_acc_b"] - hdf["va_acc_b"]).min()), 2),
            "gap_tr_va_max": round(float((hdf["tr_acc_b"] - hdf["va_acc_b"]).max()), 2),
            "gap_tr_te": round(float((hdf["tr_acc_b"] - hdf["te_acc"]).mean()), 2),
            "gap_va_te": round(float((hdf["va_acc_b"] - hdf["te_acc"]).mean()), 2),
            "best_ep_mean": round(float(hdf["best_ep"].mean()), 1),
            "stop_ep_mean": round(float(hdf["stop_ep"].mean()), 1),
        },
        "top_confusions": conf_pairs[:15],
        "per_class_top5": pc_df.sort_values("f1", ascending=False).head(5)[["kelas", "precision", "recall", "f1"]].to_dict(orient="records"),
        "per_class_bottom5": pc_df.sort_values("f1", ascending=True).head(5)[["kelas", "precision", "recall", "f1", "f1_short"]].to_dict(orient="records"),
        "per_class_min_f1": round(float(pc_df["f1"].min()), 2),
        "per_class_max_f1": round(float(pc_df["f1"].max()), 2),
        "per_signer": {
            "min_signer": signer_df.sort_values("acc_all").iloc[0].round(2).to_dict(),
            "max_signer": signer_df.sort_values("acc_all", ascending=False).iloc[0].round(2).to_dict(),
            "n_ge_94": int((signer_df["acc_all"] >= 94.0).sum()),
            "n_ge_98": int((signer_df["acc_all"] >= 98.0).sum()),
            "spearman": spearman_res,
            "mean_s_rate": round(mean_s_rate, 2),
            "mean_l_rate": round(mean_l_rate, 2),
            "worst_residuals": signer_df.sort_values("residual").head(5).round(2).to_dict(orient="records"),
        },
    }
    return stats, fold_summary, pc_df, signer_df, pd.DataFrame(pct_cm, index=labels, columns=labels)


def make_charts(fold_summary: pd.DataFrame, pc_df: pd.DataFrame, signer_df: pd.DataFrame, pct_cm_df: pd.DataFrame, stats: dict) -> None:
    CHARTS.mkdir(parents=True, exist_ok=True)
    h2 = pd.read_csv(RESULTS / H2_D01 / "history.csv")
    h2["fold"] = h2["fold"].astype(int)
    h2["epoch"] = h2["epoch"].astype(int)
    h2["is_best"] = h2["is_best"].astype(str).str.lower().isin(["true", "1", "yes"])
    hb = pd.read_csv(RESULTS / H_BASE / "history.csv") if (RESULTS / H_BASE / "history.csv").exists() else None
    labels = pc_df["kelas"].tolist()
    C = len(labels)

    # Fig 4.2: Konsistensi 5-Fold CV D01_m11_dup (5 Seed) + Val Loss terbaik (s2024)
    h_map = {r["fold"]: r["va_loss_b"] for r in stats["history_s2024"]["per_fold"]}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.2), gridspec_kw={"width_ratios": [1.85, 1.0]})
    x = np.arange(5)
    w = 0.19
    for k, (col, sd_col, lbl, clr) in enumerate([
        ("acc_mean", "acc_sd", "Accuracy", "#4c78a8"),
        ("prec_mean", "prec_sd", "Macro-Precision", "#f58518"),
        ("rec_mean", "rec_sd", "Macro-Recall", "#72b7b2"),
        ("f1_mean", "f1_sd", "Macro-F1", "#54a24b"),
    ]):
        bars = ax1.bar(x + (k - 1.5) * w, fold_summary[col], width=w, yerr=fold_summary[sd_col], capsize=3, color=clr, label=lbl, alpha=0.92)
        if col == "f1_mean":
            for b, val, sd in zip(bars, fold_summary[col], fold_summary[sd_col]):
                ax1.text(b.get_x() + b.get_width() / 2, val + sd + 0.22, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    m_acc = float(fold_summary["acc_mean"].mean())
    ax1.axhline(m_acc, color="#222222", linestyle="--", lw=1.2, label=f"Rata-rata 5 Fold ({m_acc:.2f}%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Fold {f}" for f in range(5)])
    ax1.set_ylim(88, 102.0)
    ax1.set_ylabel("Skor (%) — error bar = ±SD antar 5 seed")
    ax1.set_title("A. Metrik Klasifikasi per Fold (D01_m11_dup, 5 Seed)")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", ncol=2, fontsize=8)

    vls = [h_map[f] for f in range(5)]
    bars2 = ax2.bar(x, vls, color="#e45756", alpha=0.88, width=0.55)
    for b, val in zip(bars2, vls):
        ax2.text(b.get_x() + b.get_width() / 2, val + 0.005, f"{val:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"Fold {f}" for f in range(5)])
    ax2.set_ylim(0, 0.25)
    ax2.set_ylabel("Validation Loss (best epoch, seed 2024)")
    ax2.set_title(f"B. Val Loss Terbaik per Fold (Mean {np.mean(vls):.3f})")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    fig.suptitle("Konsistensi 5-Fold Signer-Independent Cross Validation — D01_m11_dup (M11 Duplicate)", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(CHARTS / "fig4_2_5fold_d01.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 4.3: Train Loss vs Val Loss (5 fold + Panel 6 D01 vs Baseline 01)
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2))
    af = axes.ravel()
    for f in range(5):
        ax = af[f]
        g = h2[h2["fold"] == f].sort_values("epoch")
        ax.plot(g["epoch"], g["train_loss_raw"], "--", lw=1.8, color="#0284c7", label="Train loss (CE murni)")
        ax.plot(g["epoch"], g["val_loss"], "-", lw=2.0, color="#dc2626", label="Val loss (CE murni)")
        ax.set_title(f"M11 Duplicate (D01) — Fold {f} (seed 2024)")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_ylim(0, 2.4)
        ax.grid(True, linestyle="--", alpha=0.35)
        if f == 0:
            ax.legend(loc="upper right")
    ax = af[5]
    agg = h2.groupby("epoch").agg(tr=("train_loss_raw", "mean"), va=("val_loss", "mean"), n=("fold", "count")).reset_index()
    agg = agg[agg["n"] >= 3]
    ax.plot(agg["epoch"], agg["va"], "-", lw=2.2, color="#16a34a", label="M11 Duplicate (D01) — Val loss")
    ax.plot(agg["epoch"], agg["tr"], "--", lw=1.6, color="#16a34a", alpha=0.75, label="M11 Duplicate (D01) — Train loss")
    if hb is not None:
        agg_b = hb.groupby("epoch").agg(tr=("train_loss", "mean"), va=("val_loss", "mean"), n=("fold", "count")).reset_index()
        agg_b = agg_b[agg_b["n"] >= 3]
        ax.plot(agg_b["epoch"], agg_b["va"], "-", lw=2.2, color="#dc2626", label="Baseline 01 — Val loss (overfit)")
        ax.plot(agg_b["epoch"], agg_b["tr"], "--", lw=1.6, color="#dc2626", alpha=0.65, label="Baseline 01 — Train loss")
    ax.set_title("Perbandingan Rata-rata: M11 Duplicate vs Baseline 01")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_ylim(0, 2.4)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8)
    fig.suptitle("Training Loss vs Validation Loss per Epoch — D01_m11_dup (5-Fold Signer-Independent)", fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(CHARTS / "fig4_3_train_val_loss_d01.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 4.4: Train Acc vs Val Acc
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2))
    af = axes.ravel()
    for f in range(5):
        ax = af[f]
        g = h2[h2["fold"] == f].sort_values("epoch")
        ax.plot(g["epoch"], g["train_acc"] * 100, "--", lw=1.8, color="#0284c7", label="Train Accuracy")
        ax.plot(g["epoch"], g["val_acc"] * 100, "-", lw=2.0, color="#16a34a", label="Val Accuracy")
        ax.set_title(f"M11 Duplicate (D01) — Fold {f} (seed 2024)")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(45, 102)
        ax.grid(True, linestyle="--", alpha=0.35)
        if f == 0:
            ax.legend(loc="lower right")
    ax = af[5]
    agg = h2.groupby("epoch").agg(tr=("train_acc", "mean"), va=("val_acc", "mean"), n=("fold", "count")).reset_index()
    agg = agg[agg["n"] >= 3]
    gap_end = float((agg["tr"].iloc[-1] - agg["va"].iloc[-1]) * 100)
    ax.plot(agg["epoch"], agg["tr"] * 100, "--", lw=2.0, color="#0284c7", label="Train Acc (mean 5 fold)")
    ax.plot(agg["epoch"], agg["va"] * 100, "-", lw=2.2, color="#16a34a", label="Val Acc (mean 5 fold)")
    ax.fill_between(agg["epoch"], agg["va"] * 100, agg["tr"] * 100, color="#f59e0b", alpha=0.18, label=f"Generalization gap (akhir: {gap_end:+.1f} pp)")
    ax.set_title("Rata-rata 5 Fold & Generalization Gap (D01_m11_dup)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(45, 102)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right")
    fig.suptitle("Training Accuracy vs Validation Accuracy per Epoch — D01_m11_dup", fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(CHARTS / "fig4_4_train_val_acc_d01.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 4.5: Val Loss per Epoch & Early Stopping
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2))
    af = axes.ravel()
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for f in range(5):
        ax = af[f]
        g = h2[h2["fold"] == f].sort_values("epoch")
        ep, vl = g["epoch"].to_numpy(), g["val_loss"].to_numpy()
        ax.plot(ep, vl, "-", lw=2.0, color="#0284c7", label="Val loss (seed 2024)")
        im = int(np.argmin(vl))
        br = g[g["is_best"]].iloc[-1]
        ax.scatter([ep[im]], [vl[im]], s=65, color="#16a34a", zorder=5, label=f"Min val loss (ep {ep[im]}: {vl[im]:.3f})")
        ax.scatter([br["epoch"]], [br["val_loss"]], marker="*", s=135, color="#f59e0b", edgecolor="black", lw=0.6, zorder=6, label=f"Best val F1 (ep {int(br['epoch'])}: {br['val_loss']:.3f})")
        ax.axvline(int(ep[-1]), color="#dc2626", linestyle=":", lw=1.6, label=f"Early stop (ep {int(ep[-1])})")
        ax.set_title(f"Fold {f} — Val Loss & Early Stopping")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation Loss")
        ax.set_ylim(0, 1.1)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="upper right", fontsize=7.5)
    ax = af[5]
    for f in range(5):
        g = h2[h2["fold"] == f].sort_values("epoch")
        ax.plot(g["epoch"], g["val_loss"], lw=1.8, color=colors[f], label=f"Fold {f}")
    ax.set_title("Semua 5 Fold (D01_m11_dup, seed 2024)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Loss")
    ax.set_ylim(0, 1.1)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8)
    fig.suptitle("Validation Loss per Epoch, Titik Terbaik, dan Early Stopping — D01_m11_dup", fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(CHARTS / "fig4_5_val_loss_earlystop_d01.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 4.6: LR per Epoch + Respons Val Loss
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.2))
    for f in range(5):
        g = h2[h2["fold"] == f].sort_values("epoch")
        ax1.step(g["epoch"], g["lr"], where="post", lw=2.0, color=colors[f], label=f"Fold {f}")
    ax1.set_yscale("log")
    ax1.set_title("A. Jadwal Learning Rate per Fold (D01_m11_dup, Seed 2024)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Learning Rate (skala log)")
    ax1.grid(True, which="both", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower left")
    for f in [0, 2]:
        g = h2[h2["fold"] == f].sort_values("epoch")
        ep, lrs = g["epoch"].to_numpy(), g["lr"].to_numpy()
        ax2.plot(ep, g["val_loss"], "-", lw=2.0, color=colors[f], label=f"Val loss Fold {f}")
        drops = [int(ep[i]) for i in range(1, len(lrs)) if lrs[i] < lrs[i - 1] * (1 - 1e-9)]
        for k, d_ep in enumerate(drops):
            ax2.axvline(d_ep, color=colors[f], linestyle="--", alpha=0.55, lw=1.2,
                        label=f"LR turun Fold {f} (ep {', '.join(map(str, drops))})" if k == 0 else None)
    ax2.set_title("B. Respons Validation Loss saat LR Diturunkan (Fold 0 & 2)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation Loss")
    ax2.set_ylim(0, 1.05)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8)
    fig.suptitle("Perubahan Learning Rate per Epoch & Stabilitas Optimasi — D01_m11_dup (ReduceLROnPlateau)", fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(CHARTS / "fig4_6_lr_per_epoch_d01.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 4.8: Confusion Matrix 29x29 (5 Seed x 5 Fold D01)
    pct = pct_cm_df.to_numpy()
    fig, ax = plt.subplots(figsize=(14.5, 12.5))
    im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(C))
    ax.set_yticks(range(C))
    ax.set_xticklabels(labels, rotation=90, fontsize=8.5)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("Kelas Prediksi", fontsize=10.5)
    ax.set_ylabel("Kelas Sebenarnya", fontsize=10.5)
    ax.set_title("Confusion Matrix Ternormalisasi per Baris (%) — D01_m11_dup (5 Seed × 5 Fold)", fontsize=12, fontweight="bold", pad=12)
    for i in range(C):
        for j in range(C):
            val = pct[i, j]
            if val >= 0.5:
                color = "white" if val >= 55 else ("#1a1a1a" if i == j else "#b22222")
                ax.text(j, i, f"{val:.1f}", ha="center", va="center", color=color, fontsize=6.8, fontweight="bold" if i == j else "normal")
    cbar = fig.colorbar(im, ax=ax, fraction=0.036, pad=0.02)
    cbar.set_label("Persentase Recall / Konfusi (%)")
    fig.tight_layout()
    fig.savefig(CHARTS / "fig4_8_confusion_matrix_d01.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 4.9: Precision, Recall, F1 per 29 kelas (5 Seed D01)
    df_s = pc_df.sort_values("f1", ascending=True).reset_index(drop=True)
    y = np.arange(C)
    bh = 0.27
    fig, ax = plt.subplots(figsize=(11.5, 11.0))
    ax.barh(y + bh, df_s["precision"], height=bh, color="#4c78a8", label="Precision")
    ax.barh(y, df_s["recall"], height=bh, color="#f58518", label="Recall")
    ax.barh(y - bh, df_s["f1"], height=bh, color="#54a24b", label="F1-Score")
    mf1 = float(df_s["f1"].mean())
    ax.axvline(mf1, color="#222222", linestyle="--", lw=1.3, label=f"Rata-rata Macro-F1 ({mf1:.2f}%)")
    for i, row in df_s.iterrows():
        ax.text(row["f1"] + 0.15, i - bh, f"{row['f1']:.1f}%", va="center", ha="left", fontsize=7.5, color="#2b6e24", fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(df_s["kelas"], fontsize=9)
    ax.set_xlim(85, 102.2)
    ax.set_xlabel("Skor Metrik (%) — sumbu dimulai dari 85% agar perbedaan terlihat jelas")
    ax.set_title("Precision, Recall, dan F1-Score per Kelas — D01_m11_dup (Rata-rata 5 Seed)", fontsize=11.5, fontweight="bold")
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(CHARTS / "fig4_9_per_class_d01.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 4.10: Distribusi Akurasi per 22 Signer (D01, 5 Seed)
    sdf = signer_df.sort_values("acc_all", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(11.5, 7.6))
    cols = ["#dc2626" if v < 92 else ("#f59e0b" if v < 95 else "#0284c7") for v in sdf["acc_all"]]
    ys = np.arange(len(sdf))
    ax.barh(ys, sdf["acc_all"], xerr=sdf["acc_all_sd"], capsize=3, color=cols, alpha=0.9)
    mean_s = float(sdf["acc_all"].mean())
    ax.axvline(mean_s, color="#111827", linestyle="--", lw=1.4, label=f"Rata-rata 22 Signer ({mean_s:.2f}%)")
    for i, row in sdf.iterrows():
        ax.text(row["acc_all"] + row["acc_all_sd"] + 0.25, i, f"{row['acc_all']:.1f}% (N<30: {row['pct_short']:.0f}%)", va="center", fontsize=7.8)
    ax.set_yticks(ys)
    ax.set_yticklabels([f"Signer {int(s)}" for s in sdf["subject"]], fontsize=8.8)
    ax.set_xlim(82, 106.5)
    ax.set_xlabel("Akurasi Pengenalan (%) ± SD antar 5 Seed")
    ax.set_title("Distribusi Akurasi Pengenalan pada Masing-Masing 22 Signer — D01_m11_dup (5 Seed)", fontsize=11.5, fontweight="bold")
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(CHARTS / "fig4_10_per_signer_d01.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 4.11: Scatter Korelasi Spearman (%N<30 vs Akurasi per Signer, D01)
    sp = stats["per_signer"]["spearman"]["acc_all"]
    fig, ax = plt.subplots(figsize=(9.5, 6.0))
    ax.scatter(signer_df["pct_short"], signer_df["acc_all"], s=75, color="#0284c7", edgecolor="white", lw=0.8, zorder=4)
    z = np.polyfit(signer_df["pct_short"], signer_df["acc_all"], 1)
    xs = np.linspace(signer_df["pct_short"].min(), signer_df["pct_short"].max(), 100)
    ax.plot(xs, np.poly1d(z)(xs), "--", color="#dc2626", lw=1.8, label=f"Garis tren linear (Spearman ρ = {sp['rho']:.3f}, p = {sp['p']:.4f})")
    for _, row in signer_df.iterrows():
        ax.annotate(f"S{int(row['subject'])}", (row["pct_short"], row["acc_all"]), textcoords="offset points", xytext=(5, 3), fontsize=8)
    ax.set_xlabel("Persentase Video Pendek N < 30 per Signer (%)")
    ax.set_ylabel("Akurasi Pengenalan D01_m11_dup (Rata-rata 5 Seed, %)")
    ax.set_title(f"Korelasi Spearman antara % Video Pendek dan Akurasi Per Signer — D01_m11_dup (CI 95% [{sp['ci_lo']:.3f}, {sp['ci_hi']:.3f}])", fontsize=10.5, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(CHARTS / "fig4_11_spearman_d01.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    labels = load_labels()
    stats, fold_summary, pc_df, signer_df, pct_cm_df = compute_all_stats(labels)
    (OUT / "d01_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    pc_df.to_csv(OUT / "per_class_5seed_d01.csv", index=False)
    signer_df.to_csv(OUT / "per_signer_5seed_d01.csv", index=False)
    make_charts(fold_summary, pc_df, signer_df, pct_cm_df, stats)
    print("OK! Statistik & 9 grafik D01_m11_dup tersimpan di:", OUT)
    print("Global 5-seed:", stats["global_5seed"])
    print("Subsets 5-seed:", stats["subsets_5seed"])
    print("Boot vs baselines:", stats["boot_vs_baselines"])
    print("Spearman:", stats["per_signer"]["spearman"])
    print("Worst residuals:", [(r["subject"], r["acc_all"], r["residual"]) for r in stats["per_signer"]["worst_residuals"]])
    print("Top confusions:", stats["top_confusions"][:8])


if __name__ == "__main__":
    main()
