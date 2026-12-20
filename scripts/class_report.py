"""
Laporan klasifikasi per kelas (seperti sklearn classification_report) dari results/*/predictions.csv.

Untuk satu grup run (mis. A00_m11_reference dengan beberapa seed), dihitung per run lalu dirata-ratakan:
  kelas | support | precision | recall | f1 [+ SD antar seed] | catatan (support kecil)
  baris akhir: accuracy, macro avg, weighted avg

Tiga subset: semua video, N<30, N>=30 (support = jumlah video per run, bukan dijumlahkan antar seed).
Kelas tanpa sampel pada suatu subset ditampilkan kosong (NaN), bukan 0; macro avg hanya atas kelas bersupport > 0.

Keluaran di <results>/analysis/:
  classification_report_<grup>_<subset>.csv
  classification_report_<grup>.txt          (semua subset, siap disalin ke skripsi)
  matriks_konfusi_<grup>_persen.png         (heatmap per baris, jika matplotlib tersedia)

Contoh:
  python class_report.py
  python class_report.py --group A01_m11_no_lips
  python class_report.py --group A00_m11_reference --no-plot
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(r"C:\Users\PENS\Documents\nia\skripshy")
SUBSETS = ["semua", "N<30", "N>=30"]


def cm_of(yt, yp, C):
    if len(yt) == 0:
        return np.zeros((C, C), dtype=np.int64)
    return np.bincount(yt * C + yp, minlength=C * C).reshape(C, C)


def subset_mask(nf, name):
    if name == "semua":
        return np.ones(len(nf), bool)
    return nf < 30 if name == "N<30" else nf >= 30


def load_group(results_dir: Path, group: str):
    pat = re.compile(rf"^{re.escape(group)}(_s\d+)?$")
    runs, names = [], None
    for p in sorted(results_dir.iterdir()):
        if p.is_dir() and pat.match(p.name) and (p / "predictions.csv").exists():
            runs.append((p.name, pd.read_csv(p / "predictions.csv")))
            if names is None and (p / "per_class.csv").exists():
                names = pd.read_csv(p / "per_class.csv")["kelas"].astype(str).tolist()
    return runs, names


def run_metrics(cm):
    """Metrik satu run dari matriks konfusi:
    macro hanya memakai kelas yang punya sampel asli (support > 0) pada subset; weighted memakai bobot support."""
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    sup = cm.sum(1).astype(float)
    with np.errstate(all="ignore"):
        p0 = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        r0 = np.where(sup > 0, tp / np.maximum(sup, 1), 0.0)
        f0 = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
    # Hanya kelas bersupport > 0 agar FP ke kelas tanpa sampel asli tidak menurunkan macro avg
    present = sup > 0
    macro = [x[present].mean() if present.any() else np.nan for x in (p0, r0, f0)]
    w = sup / max(sup.sum(), 1)
    weighted = [(x * w).sum() for x in (p0, r0, f0)]
    # nilai per kelas untuk ditampilkan: kelas tanpa sampel pada subset -> NaN (bukan 0)
    show = [np.where(sup > 0, x, np.nan) for x in (p0, r0, f0)]
    acc = tp.sum() / max(cm.sum(), 1)
    return show, macro, weighted, sup, acc


def build_report(runs, names, subset, min_support=10):
    C = len(names)
    SH, MA, WE, S, A = [], [], [], [], []
    for _, pr in runs:
        m = subset_mask(pr["n_frames"].to_numpy(int), subset)
        cm = cm_of(pr["y_true"].to_numpy(int)[m], pr["y_pred"].to_numpy(int)[m], C)
        show, macro, weighted, sup, acc = run_metrics(cm)
        SH.append(show); MA.append(macro); WE.append(weighted); S.append(sup); A.append(acc)
    SH = np.array(SH)          # (runs, 3, C)
    S = np.stack(S)
    sup = S.mean(0)
    with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore")
        mean_pr = 100 * np.nanmean(SH, axis=0)  # (3, C)
        sd_f1 = 100 * np.nanstd(SH[:, 2, :], axis=0, ddof=1) if len(runs) > 1 else None
    df = pd.DataFrame({"kelas": names, "support": sup.round(0).astype(int),
                       "precision": mean_pr[0], "recall": mean_pr[1], "f1": mean_pr[2]})
    if sd_f1 is not None:
        df["f1_sd_seed"] = sd_f1
    df["catatan"] = np.where(sup == 0, "tidak ada sampel pada subset", np.where(sup < min_support, f"support < {min_support}, tidak stabil", ""))
    tot = int(round(S.sum(1).mean()))
    MA, WE = 100 * np.array(MA).mean(0), 100 * np.array(WE).mean(0)
    rows = [{"kelas": "accuracy", "support": tot, "f1": 100 * np.mean(A)},
            {"kelas": "macro avg", "support": tot, "precision": MA[0], "recall": MA[1], "f1": MA[2]},
            {"kelas": "weighted avg", "support": tot, "precision": WE[0], "recall": WE[1], "f1": WE[2]}]
    out = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
    return out.round(2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=BASE / "results")
    ap.add_argument("--group", default="A00_m11_reference")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args()

    out_dir = a.out_dir or (a.results_dir / "analysis")
    out_dir.mkdir(parents=True, exist_ok=True)
    runs, names = load_group(a.results_dir, a.group)
    if not runs:
        raise SystemExit(f"Tidak ada run untuk grup '{a.group}' di {a.results_dir}")
    C = max(int(pr["y_true"].max()) for _, pr in runs) + 1
    if names is None or len(names) != C:
        names = [f"kelas{i}" for i in range(C)]
    print(f"Grup {a.group}: {len(runs)} run ({', '.join(n for n, _ in runs)}), {C} kelas")

    texts = []
    for s in SUBSETS:
        rep = build_report(runs, names, s)
        rep.to_csv(out_dir / f"classification_report_{a.group}_{s.replace('<', 'lt').replace('>=', 'ge')}.csv", index=False)
        t = f"\n=== LAPORAN KLASIFIKASI ({a.group}, subset {s}, rata-rata {len(runs)} seed; %) ===\n" + rep.to_string(index=False)
        print(t)
        texts.append(t)
    (out_dir / f"classification_report_{a.group}.txt").write_text("\n".join(texts), encoding="utf-8")

    if not a.no_plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            cm = sum(cm_of(pr["y_true"].to_numpy(int), pr["y_pred"].to_numpy(int), C) for _, pr in runs)
            pct = 100 * cm / np.maximum(cm.sum(1, keepdims=True), 1)
            fig, ax = plt.subplots(figsize=(max(8, C * 0.45), max(7, C * 0.42)))
            im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
            ax.set_xticks(range(C)); ax.set_yticks(range(C))
            ax.set_xticklabels(names, rotation=90, fontsize=7); ax.set_yticklabels(names, fontsize=7)
            ax.set_xlabel("Prediksi"); ax.set_ylabel("Kelas sebenarnya")
            ax.set_title(f"Matriks konfusi ternormalisasi per baris (%), {a.group}")
            fig.colorbar(im, ax=ax, fraction=0.04)
            fig.tight_layout()
            fig.savefig(out_dir / f"matriks_konfusi_{a.group}_persen.png", dpi=200)
            print(f"\nGambar: {out_dir / f'matriks_konfusi_{a.group}_persen.png'}")
        except Exception as e:  # matplotlib opsional
            print(f"(Gambar dilewati: {e})")
    print(f"Tabel tersimpan di: {out_dir}")


if __name__ == "__main__":
    main()