"""
Analisis dan perbandingan semua run di results/*/predictions.csv.

Menjawab evaluasi:
  1  Performa utama      : mean ± SD antar fold dan antar seed + nilai per fold (tabel_utama.csv, per_fold_*.csv)
  2  Subset N<30 / N>=30 : kolom per subset pada tabel yang sama
  3  Per kelas           : recall, F1, recall pendek/panjang, pasangan tertukar terbanyak (per_kelas_*.csv, konfusi_teratas.csv)
  4  Per signer          : akurasi tiap signer (per_signer_*.csv)
  5  Baseline            : otomatis muncul sebagai grup di tabel utama
  6  Ablasi              : selisih berpasangan terhadap run referensi (berpasangan_vs_referensi.csv)
  7  Penanganan N<30     : grup D01/D02 pada tabel yang sama, baca kolom subset N<30
  8  Uji statistik       : selisih + interval bootstrap per signer, selisih per fold, Wilcoxon
  9  Ketahanan           : grup dengan tag @refoldX / @loso dibandingkan dengan referensi pada partisi yang sama
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from scipy.stats import wilcoxon
except Exception:
    wilcoxon = None

BASE = Path(r"C:\Users\PENS\Documents\nia\skripshy")
SUBSETS = ["semua", "N<30", "N>=30"]


def cm_of(yt: np.ndarray, yp: np.ndarray, C: int) -> np.ndarray:
    if len(yt) == 0:
        return np.zeros((C, C), dtype=np.int64)
    return np.bincount(yt * C + yp, minlength=C * C).reshape(C, C)


def acc_f1(cm: np.ndarray):
    """cm: (..., C, C). Return (akurasi, macro-F1); macro-F1 hanya atas kelas bersupport > 0 pada subset."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1).astype(float)
    fp = cm.sum(-2) - tp
    fn = cm.sum(-1) - tp
    denom = 2 * tp + fp + fn
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
    # Hanya kelas dengan sampel sebenarnya (support > 0), agar FP ke kelas bersupport 0 tidak menyisipkan F1=0
    present = cm.sum(-1) > 0
    tot = cm.sum((-2, -1))
    acc = np.where(tot > 0, tp.sum(-1) / np.maximum(tot, 1), np.nan)
    mf1 = np.where(present.any(-1), (f1 * present).sum(-1) / np.maximum(present.sum(-1), 1), np.nan)
    return acc, mf1


def per_class_f1_from_cm(cm: np.ndarray) -> np.ndarray:
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    denom = 2 * tp + fp + fn
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1), np.nan)


def subset_mask(n_frames: np.ndarray, name: str) -> np.ndarray:
    if name == "semua":
        return np.ones(len(n_frames), bool)
    return n_frames < 30 if name == "N<30" else n_frames >= 30


class Run:
    def __init__(self, name: str, pr: pd.DataFrame, seed: int, C: int):
        self.name = name
        self.group = re.sub(r"_s\d+$", "", name)
        self.base, self.tag = (self.group.split("@", 1) + [""])[:2] if "@" in self.group else (self.group, "")
        self.seed = seed
        self.pr = pr
        self.C = C
        self.yt = pr["y_true"].to_numpy(int)
        self.yp = pr["y_pred"].to_numpy(int)
        self.nf = pr["n_frames"].to_numpy(int)
        self.sub = pr["subject"].to_numpy(int)
        self.fold = pr["fold"].to_numpy(int)
        self._cache = {}

    def cm(self, subset="semua", by=None, key=None):
        m = subset_mask(self.nf, subset)
        if by is None:
            return cm_of(self.yt[m], self.yp[m], self.C)
        arr = self.sub if by == "signer" else self.fold
        return cm_of(self.yt[m & (arr == key)], self.yp[m & (arr == key)], self.C)

    def keyed_cms(self, by: str, subset: str, keys: np.ndarray) -> np.ndarray:
        ck = (by, subset, len(keys))
        if ck not in self._cache:
            self._cache[ck] = np.stack([self.cm(subset, by, k) for k in keys])
        return self._cache[ck]


def load_runs(results_dir: Path, include: str | None, exclude: str | None):
    runs, names = [], None
    for p in sorted(results_dir.iterdir()):
        f = p / "predictions.csv"
        if not p.is_dir() or not f.exists():
            continue
        if include and not re.search(include, p.name):
            continue
        if exclude and re.search(exclude, p.name):
            continue
        pr = pd.read_csv(f)
        if not {"y_true", "y_pred", "n_frames", "subject", "fold"}.issubset(pr.columns):
            print(f"[lewati] {p.name}: kolom predictions.csv tidak lengkap")
            continue
        m = re.search(r"_s(\d+)$", p.name)
        if m:
            seed = int(m.group(1))
        else:
            seed = 42
            cfg = p / "config.json"
            if cfg.exists():
                try:
                    seed = int(json.loads(cfg.read_text(encoding="utf-8")).get("seed", 42))
                except Exception:
                    pass
        if names is None and (p / "per_class.csv").exists():
            names = pd.read_csv(p / "per_class.csv")["kelas"].astype(str).tolist()
        runs.append((p.name, pr, seed))
    if not runs:
        return [], []
    C = max([int(pr["y_true"].max()) for _, pr, _ in runs] + [int(pr["y_pred"].max()) for _, pr, _ in runs]) + 1
    if names is None or len(names) != C:
        names = [f"kelas{i}" for i in range(C)]
    return [Run(n, pr, s, C) for n, pr, s in runs], names


def tabel_utama(groups: dict, ref: str) -> pd.DataFrame:
    rows = []
    for g, runs in groups.items():
        row = {"grup": g, "n_run": len(runs), "seed": ",".join(str(r.seed) for r in runs)}
        for sname in SUBSETS:
            per_run = []
            for r in runs:
                m = subset_mask(r.nf, sname)
                folds = [f for f in np.unique(r.fold) if (m & (r.fold == f)).any()]
                cms = np.stack([r.cm(sname, "fold", f) for f in folds])
                fa, ff = acc_f1(cms)
                pa, pf = acc_f1(r.cm(sname))
                per_run.append(
                    (
                        fa.mean(),
                        fa.std(ddof=1) if len(fa) > 1 else np.nan,
                        ff.mean(),
                        ff.std(ddof=1) if len(ff) > 1 else np.nan,
                        float(pa),
                        float(pf),
                        len(folds),
                    )
                )
            a = np.array(per_run, float)
            pre = sname
            row[f"{pre}_n"] = int(subset_mask(runs[0].nf, sname).sum())
            row[f"{pre}_acc"] = 100 * np.nanmean(a[:, 0])
            row[f"{pre}_acc_sd_fold"] = 100 * np.nanmean(a[:, 1])
            row[f"{pre}_acc_sd_seed"] = 100 * np.std(a[:, 0], ddof=1) if len(a) > 1 else np.nan
            row[f"{pre}_f1"] = 100 * np.nanmean(a[:, 2])
            row[f"{pre}_f1_sd_fold"] = 100 * np.nanmean(a[:, 3])
            row[f"{pre}_f1_sd_seed"] = 100 * np.std(a[:, 2], ddof=1) if len(a) > 1 else np.nan
            row[f"{pre}_acc_gabungan"] = 100 * np.mean(a[:, 4])
            row[f"{pre}_f1_gabungan"] = 100 * np.mean(a[:, 5])
        row["n_fold"] = int(a[0, 6]) if len(a) else 0
        rows.append(row)
    df = pd.DataFrame(rows)
    df["_ref"] = (df.grup != ref).astype(int)
    df = df.sort_values(["_ref", "grup"]).drop(columns="_ref").reset_index(drop=True)
    return df.round(3)


def per_fold_reference(runs_ref: list[Run]) -> pd.DataFrame:
    folds = sorted(int(f) for f in np.unique(runs_ref[0].fold))
    rows = []
    for f in folds:
        accs, f1s = [], []
        for r in runs_ref:
            a, mf = acc_f1(r.cm("semua", "fold", f))
            accs.append(100 * float(a))
            f1s.append(100 * float(mf))
        m_fold = runs_ref[0].fold == f
        rows.append(
            {
                "fold": f,
                "n_video": int(m_fold.sum()),
                "n_signer": int(len(np.unique(runs_ref[0].sub[m_fold]))),
                "persen_N<30": round(100 * float((runs_ref[0].nf[m_fold] < 30).mean()), 1),
                "acc_mean": round(float(np.mean(accs)), 2),
                "acc_sd_seed": round(float(np.std(accs, ddof=1)), 2) if len(accs) > 1 else np.nan,
                "f1_mean": round(float(np.mean(f1s)), 2),
                "f1_sd_seed": round(float(np.std(f1s, ddof=1)), 2) if len(f1s) > 1 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def per_signer(runs_ref, signers):
    rows, accs = [], []
    for r in runs_ref:
        cms = r.keyed_cms("signer", "semua", signers)
        accs.append(acc_f1(cms)[0])
    accs = np.stack(accs)
    nf = pd.DataFrame({"subject": runs_ref[0].sub, "n_frames": runs_ref[0].nf, "fold": runs_ref[0].fold})
    for j, s in enumerate(signers):
        g = nf[nf.subject == s]
        rows.append(
            {
                "signer": int(s),
                "n_video": len(g),
                "persen_N<30": round(100 * (g.n_frames < 30).mean(), 1),
                "fold": int(g.fold.iloc[0]) if len(g) else -1,
                "akurasi": round(100 * np.nanmean(accs[:, j]), 2),
                "sd_antar_run": round(100 * np.nanstd(accs[:, j], ddof=1), 2) if len(accs) > 1 else np.nan,
            }
        )
    return pd.DataFrame(rows).sort_values("akurasi").reset_index(drop=True)


def per_class(runs_ref, names):
    C = runs_ref[0].C
    rec = {s: [] for s in SUBSETS}
    f1s = {s: [] for s in SUBSETS}
    for r in runs_ref:
        for s in SUBSETS:
            cm = r.cm(s)
            tot = cm.sum(1)
            rec[s].append(np.where(tot > 0, np.diag(cm) / np.maximum(tot, 1), np.nan))
            f1s[s].append(per_class_f1_from_cm(cm))
    out = pd.DataFrame({"kelas": names})
    with np.errstate(invalid="ignore"):
        for s in SUBSETS:
            arr_r = np.stack(rec[s])
            arr_f = np.stack(f1s[s])
            out[f"recall_{s}"] = np.where(np.isnan(arr_r).all(0), np.nan, 100 * np.nanmean(arr_r, axis=0))
            out[f"f1_{s}"] = np.where(np.isnan(arr_f).all(0), np.nan, 100 * np.nanmean(arr_f, axis=0))
        if len(runs_ref) > 1:
            arr_fs = np.stack(f1s["semua"])
            out["f1_semua_sd_seed"] = np.where(np.isnan(arr_fs).all(0), np.nan, 100 * np.nanstd(arr_fs, axis=0, ddof=1))
    cm_all = sum(r.cm("semua") for r in runs_ref)
    out["n_video_per_run"] = (cm_all.sum(1) / len(runs_ref)).round(0).astype(int)
    off = cm_all.copy()
    np.fill_diagonal(off, 0)
    pairs = []
    for i in range(C):
        for j in range(C):
            if off[i, j] > 0:
                pairs.append(
                    {
                        "benar": names[i],
                        "tertebak": names[j],
                        "jumlah_rata2_per_run": round(off[i, j] / len(runs_ref), 2),
                        "persen_dari_kelas_benar": round(100 * off[i, j] / max(cm_all[i].sum(), 1), 2),
                    }
                )
    pairs = pd.DataFrame(pairs).sort_values("jumlah_rata2_per_run", ascending=False).head(25).reset_index(drop=True)
    return out.round(2), pairs, cm_all


def paired(groups: dict, ref: str, signers: np.ndarray, n_boot: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    S = len(signers)
    W = rng.multinomial(S, np.ones(S) / S, size=n_boot).astype(np.float64)
    ones = np.ones((1, S))
    cache = {}

    def boot_metric(run, sname):
        k = (run.name, sname)
        if k not in cache:
            cms = run.keyed_cms("signer", sname, signers).astype(np.float64)
            both = np.einsum("bs,sij->bij", np.concatenate([ones, W]), cms)
            cache[k] = acc_f1(both)
        return cache[k]

    rows = []
    for g, runs in groups.items():
        tag = runs[0].tag
        base_ref = f"{ref.split('@')[0]}@{tag}" if tag else ref.split("@")[0]
        if g == base_ref or base_ref not in groups:
            continue
        common = {r.seed for r in runs} & {r.seed for r in groups[base_ref]}
        if not common:
            print(f"[lewati] {g}: tidak ada seed yang sama dengan {base_ref}")
            continue
        rruns = [r for r in groups[base_ref] if r.seed in common]
        runs = [r for r in runs if r.seed in common]
        for sname in SUBSETS:
            res = {}
            for label, rs in (("ref", rruns), ("grp", runs)):
                accs = np.mean([boot_metric(r, sname)[0] for r in rs], axis=0)
                f1s = np.mean([boot_metric(r, sname)[1] for r in rs], axis=0)
                res[label] = (accs, f1s)
            row = {
                "grup": g,
                "referensi": base_ref,
                "subset": sname,
                "seed_cocok": ",".join(str(x) for x in sorted(common)),
                "n_run_ref": len(rruns),
                "n_run_grup": len(runs),
            }
            for mi, mname in enumerate(["acc", "f1"]):
                d = 100 * (res["ref"][mi] - res["grp"][mi])
                lo, hi = np.nanpercentile(d[1:], [2.5, 97.5])
                row[f"{mname}_ref"] = round(100 * res["ref"][mi][0], 2)
                row[f"{mname}_grup"] = round(100 * res["grp"][mi][0], 2)
                row[f"{mname}_delta"] = round(d[0], 2)
                row[f"{mname}_ci_low"] = round(lo, 2)
                row[f"{mname}_ci_high"] = round(hi, 2)
                row[f"{mname}_p_delta>0"] = round(float(np.nanmean(d[1:] > 0)), 3)
            if sname == "semua":
                per_seed = []
                for r in runs:
                    mates = [x for x in rruns if x.seed == r.seed]
                    if not mates:
                        continue
                    rr = mates[0]
                    fr, fg = np.unique(rr.fold), np.unique(r.fold)
                    if len(fr) != len(fg) or (fr != fg).any():
                        continue
                    fa_r = acc_f1(np.stack([rr.cm("semua", "fold", f) for f in fr]))[0]
                    fa_g = acc_f1(np.stack([r.cm("semua", "fold", f) for f in fg]))[0]
                    per_seed.append(100 * (fa_r - fa_g))
                diffs = np.nanmean(np.stack(per_seed), axis=0) if per_seed else np.array([])
                row["fold_delta_mean"] = round(float(diffs.mean()), 2) if len(diffs) else np.nan
                row["fold_positif"] = f"{int((diffs > 0).sum())}/{len(diffs)}" if len(diffs) else ""
                row["wilcoxon_p"] = (
                    round(float(wilcoxon(diffs).pvalue), 4)
                    if wilcoxon is not None and len(diffs) >= 6 and np.any(diffs != 0)
                    else np.nan
                )
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=BASE / "results")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--reference", default="A00_m11_reference")
    ap.add_argument("--lips-group", default="A01_m11_no_lips")
    ap.add_argument("--include", default=None, help="Regex nama run yang disertakan.")
    ap.add_argument("--exclude", default=None, help="Regex nama run yang dikecualikan.")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    out_dir = a.out_dir or (a.results_dir / "analysis")
    out_dir.mkdir(parents=True, exist_ok=True)
    runs, names = load_runs(a.results_dir, a.include, a.exclude)
    if not runs:
        raise SystemExit(f"Tidak ada run dengan predictions.csv di {a.results_dir}")
    groups: dict[str, list] = {}
    for r in runs:
        groups.setdefault(r.group, []).append(r)
    print(f"{len(runs)} run, {len(groups)} grup, {runs[0].C} kelas")
    if a.reference not in groups:
        raise SystemExit(f"Grup referensi '{a.reference}' tidak ditemukan. Grup tersedia: {sorted(groups)}")
    signers = np.unique(np.concatenate([r.sub for r in groups[a.reference]]))
    lines = []

    def show(title, df):
        s = f"\n=== {title} ===\n" + df.to_string(index=False)
        print(s)
        lines.append(s)

    # 1, 2, 5, 7, 9
    t1 = tabel_utama(groups, a.reference)
    t1.to_csv(out_dir / "tabel_utama.csv", index=False)
    compact = t1[
        [
            "grup",
            "n_run",
            "n_fold",
            "semua_acc",
            "semua_acc_sd_fold",
            "semua_acc_sd_seed",
            "semua_f1",
            "N<30_acc",
            "N<30_f1",
            "N>=30_acc",
            "N>=30_f1",
        ]
    ]
    show("TABEL UTAMA (%; sd_fold = SD antar fold; sd_seed = SD antar seed)", compact)

    ref_runs = groups[a.reference]
    pf = per_fold_reference(ref_runs)
    pf.to_csv(out_dir / f"per_fold_{a.reference}.csv", index=False)
    show(f"PER FOLD ({a.reference})", pf)

    # 4
    ps = per_signer(ref_runs, signers)
    ps.to_csv(out_dir / f"per_signer_{a.reference}.csv", index=False)
    show(f"PER SIGNER ({a.reference}), akurasi terendah dulu", ps.head(8))
    print(
        f"akurasi antar signer: min {ps.akurasi.min():.2f} | median {ps.akurasi.median():.2f} "
        f"| maks {ps.akurasi.max():.2f} | SD {ps.akurasi.std():.2f}"
    )
    mat = {}
    for g, rs in groups.items():
        sig_g = np.unique(np.concatenate([r.sub for r in rs]))
        if len(sig_g) != len(signers):
            continue
        mat[g] = [
            100 * np.nanmean([acc_f1(r.keyed_cms("signer", "semua", signers))[0][j] for r in rs])
            for j in range(len(signers))
        ]
    pd.DataFrame(mat, index=signers).round(2).rename_axis("signer").to_csv(out_dir / "per_signer_semua_grup.csv")

    # 3
    pc, pairs, cm_all = per_class(ref_runs, names)
    pc.sort_values("recall_semua").to_csv(out_dir / f"per_kelas_{a.reference}.csv", index=False)
    pairs.to_csv(out_dir / "konfusi_teratas.csv", index=False)
    pd.DataFrame(cm_all, index=names, columns=names).to_csv(out_dir / f"matriks_konfusi_{a.reference}.csv")
    show("KELAS DENGAN RECALL TERENDAH", pc.sort_values("recall_semua").head(8))
    show("PASANGAN KELAS PALING SERING TERTUKAR", pairs.head(10))

    if a.lips_group in groups and a.lips_group != a.reference:
        pc2, _, _ = per_class(groups[a.lips_group], names)
        diff = pd.DataFrame(
            {
                "kelas": names,
                "recall_ref": pc.recall_semua,
                "recall_tanpa": pc2.recall_semua,
                "delta_recall": (pc.recall_semua - pc2.recall_semua).round(2),
                "f1_ref": pc.f1_semua,
                "f1_tanpa": pc2.f1_semua,
                "delta_f1": (pc.f1_semua - pc2.f1_semua).round(2),
                "delta_recall_N<30": (pc["recall_N<30"] - pc2["recall_N<30"]).round(2),
            }
        )
        diff.sort_values("delta_f1").to_csv(out_dir / f"per_kelas_selisih_vs_{a.lips_group}.csv", index=False)
        show(
            f"SELISIH PER KELAS: {a.reference} - {a.lips_group} (positif = bibir membantu)",
            pd.concat([diff.sort_values("delta_f1").head(4), diff.sort_values("delta_f1").tail(4)]),
        )

    # 6, 7, 8, 9
    pt = paired(groups, a.reference, signers, a.n_boot, a.seed)
    pt.to_csv(out_dir / "berpasangan_vs_referensi.csv", index=False)
    if len(pt):
        show(
            "SELISIH BERPASANGAN vs REFERENSI (Delta = ref - grup, poin %; CI 95% bootstrap per signer)",
            pt[pt.subset == "semua"][
                [
                    "grup",
                    "referensi",
                    "acc_delta",
                    "acc_ci_low",
                    "acc_ci_high",
                    "acc_p_delta>0",
                    "f1_delta",
                    "f1_ci_low",
                    "f1_ci_high",
                    "fold_delta_mean",
                    "fold_positif",
                    "wilcoxon_p",
                ]
            ],
        )
        show(
            "SELISIH PADA VIDEO PENDEK (N<30)",
            pt[pt.subset == "N<30"][
                ["grup", "acc_delta", "acc_ci_low", "acc_ci_high", "f1_delta", "f1_ci_low", "f1_ci_high"]
            ],
        )
    else:
        print("\n(Belum ada grup pembanding pada partisi yang sama dengan referensi.)")

    (out_dir / "ringkasan_evaluasi.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nTabel tersimpan di: {out_dir}")


if __name__ == "__main__":
    main()
