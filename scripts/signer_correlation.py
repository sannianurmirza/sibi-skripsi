"""
Korelasi antara akurasi per signer dan persentase video pendek (N<30), dari seluruh 22 signer.

Yang dihitung (dari results/<grup>*/predictions.csv, dirata-ratakan atas seed):
  1. Spearman: akurasi_semua  vs %video_pendek   (rho, p, CI 95% bootstrap per signer)
  2. Spearman: akurasi_N>=30  vs %video_pendek   -> apakah signer "pendek" juga lebih sulit pada video panjangnya
  3. Spearman: akurasi_N<30   vs %video_pendek
  4. Dekomposisi komposisi durasi: akurasi yang DIHARAPKAN bila kesulitan hanya bergantung pada panjang video
        harapan = %pendek x akurasi_pendek_rata2 + (1-%pendek) x akurasi_panjang_rata2   (rata2 antar signer)
     residual = akurasi_aktual - harapan; residual sangat negatif = signer sulit di luar efek panjang video.

Catatan penafsiran: n = 22 signer, jadi daya uji rendah dan korelasi tidak membuktikan sebab-akibat.

Keluaran (<results>/analysis/signer/): per_signer_detail.csv, korelasi.csv, laporan_korelasi.txt, scatter_signer.png

Contoh:
  python signer_correlation.py
  python signer_correlation.py --group A00_m11_reference --min-video 10
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

BASE = Path(r"C:\Users\PENS\Documents\nia\skripshy")


def load_group(results_dir: Path, group: str):
    pat = re.compile(rf"^{re.escape(group)}(_s\d+)?$")
    runs = []
    for p in sorted(results_dir.iterdir()):
        if p.is_dir() and pat.match(p.name) and (p / "predictions.csv").exists():
            runs.append((p.name, pd.read_csv(p / "predictions.csv")))
    return runs


def per_signer_table(runs) -> pd.DataFrame:
    rows = []
    signers = sorted(set(np.concatenate([pr["subject"].unique() for _, pr in runs])))
    for s in signers:
        accs = {"semua": [], "pendek": [], "panjang": []}
        n = n_short = 0
        for _, pr in runs:
            g = pr[pr["subject"] == s]
            if len(g) == 0:
                continue
            ok = (g["y_true"] == g["y_pred"]).to_numpy()
            short = (g["n_frames"] < 30).to_numpy()
            n, n_short = len(g), int(short.sum())
            accs["semua"].append(ok.mean())
            accs["pendek"].append(ok[short].mean() if short.any() else np.nan)
            accs["panjang"].append(ok[~short].mean() if (~short).any() else np.nan)
        rows.append({"signer": int(s), "n_video": n, "n_pendek": n_short, "n_panjang": n - n_short,
                     "persen_pendek": 100 * n_short / n,
                     "akurasi_semua": 100 * np.nanmean(accs["semua"]),
                     "akurasi_pendek": 100 * np.nanmean(accs["pendek"]) if n_short > 0 else np.nan,
                     "akurasi_panjang": 100 * np.nanmean(accs["panjang"]) if n - n_short > 0 else np.nan,
                     "sd_antar_seed": 100 * np.nanstd(accs["semua"], ddof=1) if len(accs["semua"]) > 1 else np.nan})
    return pd.DataFrame(rows)


def corr_with_ci(x, y, n_boot, rng):
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = ~(np.isnan(x) | np.isnan(y))
    x, y = x[m], y[m]
    if len(x) < 5:
        return dict(n=len(x), rho=np.nan, p=np.nan, ci_low=np.nan, ci_high=np.nan)
    rho, p = spearmanr(x, y)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(x), len(x))
        if len(set(x[i])) < 2 or len(set(y[i])) < 2:
            continue
        boots.append(spearmanr(x[i], y[i])[0])
    lo, hi = np.percentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan)
    return dict(n=len(x), rho=rho, p=p, ci_low=lo, ci_high=hi)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=BASE / "results")
    ap.add_argument("--group", default="A00_m11_reference")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--min-video", type=int, default=10, help="Minimum video per subset agar akurasi subset dipakai.")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args()

    out_dir = a.out_dir or (a.results_dir / "analysis" / "signer")
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = load_group(a.results_dir, a.group)
    if not runs:
        raise SystemExit(f"Tidak ada run untuk grup '{a.group}' di {a.results_dir}")
    t = per_signer_table(runs)
    print(f"Grup {a.group}: {len(runs)} run, {len(t)} signer")

    # dekomposisi komposisi durasi
    mean_short = np.nanmean(t.akurasi_pendek[t.n_pendek >= a.min_video])
    mean_long = np.nanmean(t.akurasi_panjang[t.n_panjang >= a.min_video])
    p_short = t.persen_pendek / 100
    t["akurasi_harapan_dari_durasi"] = p_short * mean_short + (1 - p_short) * mean_long
    t["residual"] = t.akurasi_semua - t.akurasi_harapan_dari_durasi

    rng = np.random.default_rng(a.seed)
    long_ok = t.n_panjang >= a.min_video
    short_ok = t.n_pendek >= a.min_video
    res = [
        ("akurasi_semua vs %pendek", corr_with_ci(t.persen_pendek, t.akurasi_semua, a.n_boot, rng)),
        ("akurasi_N>=30 vs %pendek", corr_with_ci(t.persen_pendek[long_ok], t.akurasi_panjang[long_ok], a.n_boot, rng)),
        ("akurasi_N<30 vs %pendek", corr_with_ci(t.persen_pendek[short_ok], t.akurasi_pendek[short_ok], a.n_boot, rng)),
    ]
    corr = pd.DataFrame([{"hubungan": k, **v} for k, v in res]).round(3)

    t.round(2).to_csv(out_dir / "per_signer_detail.csv", index=False)
    corr.to_csv(out_dir / "korelasi.csv", index=False)

    # Catatan: mean_short & mean_long sudah dalam persen (0-100), jadi tidak dikali 100 lagi
    lines = [f"=== KORELASI SPEARMAN ({a.group}, {len(runs)} seed, {len(t)} signer) ===", corr.to_string(index=False),
             "", f"Akurasi rata-rata antar signer: pendek {mean_short:.2f}% | panjang {mean_long:.2f}%",
             "", "=== SIGNER PALING SULIT DI LUAR EFEK PANJANG VIDEO (residual terendah) ===",
             t.sort_values("residual").head(6)[["signer", "n_video", "persen_pendek", "akurasi_semua",
                                                "akurasi_harapan_dari_durasi", "residual", "akurasi_panjang"]].round(2).to_string(index=False),
             "", "=== 8 SIGNER DENGAN AKURASI TERENDAH ===",
             t.sort_values("akurasi_semua").head(8)[["signer", "n_video", "persen_pendek", "akurasi_semua",
                                                     "akurasi_pendek", "akurasi_panjang"]].round(2).to_string(index=False),
             "", "Catatan: n = 22 signer; korelasi tidak membuktikan sebab-akibat. CI mencakup 0 berarti tidak ada bukti hubungan monoton."]
    text = "\n".join(lines)
    print("\n" + text)
    (out_dir / "laporan_korelasi.txt").write_text(text, encoding="utf-8")

    if not a.no_plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
            r0 = res[0][1]
            ax[0].scatter(t.persen_pendek, t.akurasi_semua, s=28)
            for _, r in t.iterrows():
                ax[0].annotate(str(int(r.signer)), (r.persen_pendek, r.akurasi_semua), fontsize=7, xytext=(3, 3), textcoords="offset points")
            ax[0].set_xlabel("Persentase video pendek (N<30) per signer (%)")
            ax[0].set_ylabel("Akurasi per signer (%)")
            ax[0].set_title(f"Semua video: rho={r0['rho']:.2f}, p={r0['p']:.3f}")
            r1 = res[1][1]
            ax[1].scatter(t.persen_pendek[long_ok], t.akurasi_panjang[long_ok], s=28, color="tab:green")
            for _, r in t[long_ok].iterrows():
                ax[1].annotate(str(int(r.signer)), (r.persen_pendek, r.akurasi_panjang), fontsize=7, xytext=(3, 3), textcoords="offset points")
            ax[1].set_xlabel("Persentase video pendek (N<30) per signer (%)")
            ax[1].set_ylabel("Akurasi pada video N>=30 (%)")
            ax[1].set_title(f"Hanya video panjang: rho={r1['rho']:.2f}, p={r1['p']:.3f}")
            for x in ax:
                x.grid(alpha=0.3)
            fig.tight_layout()
            fig.savefig(out_dir / "scatter_signer.png", dpi=200)
            print(f"\nGambar: {out_dir / 'scatter_signer.png'}")
        except Exception as e:
            print(f"(Gambar dilewati: {e})")
    print(f"Tabel tersimpan di: {out_dir}")


if __name__ == "__main__":
    main()
