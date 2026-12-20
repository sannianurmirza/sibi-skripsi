"""
Bagian C: Laporan adil perbandingan tiga strategi penanganan video pendek (N < 30):
  - pad    : A00_m11_reference (zero post-padding + mask)
  - dup    : D01_m11_dup (duplikasi merata)
  - interp : D02_m11_interp (interpolasi fitur)

Hanya membaca predictions.csv di results/ (dan berkas opsional di results/analysis/short_video/).
Menyimpan keluaran di results/analysis/short_video/:
  - tabel_per_seed.csv
  - ringkasan_metode.csv
  - selisih_berpasangan.csv
  - laporan.txt
  - grafik_akurasi_Nlt30.png (dpi 200)

Contoh pemakaian:
  python scripts/report_short_video.py --duration-check
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.tree import DecisionTreeClassifier

BASE = Path(r"C:\Users\PENS\Documents\nia\skripshy")
RESULTS = BASE / "results"
OUT_DIR = RESULTS / "analysis" / "short_video"

TARGET_SEEDS = [42, 7, 123, 2024, 99]
SUBSETS = ["semua", "N<30", "N>=30"]
METODE_GRUP = [
    ("pad", "A00_m11_reference"),
    ("dup", "D01_m11_dup"),
    ("interp", "D02_m11_interp"),
]
PASANGAN = [
    ("pad", "dup"),
    ("pad", "interp"),
    ("dup", "interp"),
]


def nama_run(base_group: str, seed: int) -> str:
    return base_group if seed == 42 else f"{base_group}_s{seed}"


def subset_mask(n_frames: np.ndarray, subset: str) -> np.ndarray:
    if subset == "semua":
        return np.ones(len(n_frames), dtype=bool)
    return n_frames < 30 if subset == "N<30" else n_frames >= 30


def cm_of(yt: np.ndarray, yp: np.ndarray, C: int) -> np.ndarray:
    if len(yt) == 0:
        return np.zeros((C, C), dtype=np.int64)
    return np.bincount(yt * C + yp, minlength=C * C).reshape(C, C)


def acc_f1_from_cm(cm: np.ndarray):
    """cm: (..., C, C). Akurasi dan macro-F1 hanya atas kelas yang punya sampel asli (support > 0)."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1).astype(float)
    fp = cm.sum(-2) - tp
    fn = cm.sum(-1) - tp
    denom = 2 * tp + fp + fn
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
    # Hanya kelas bersupport > 0 pada subset agar FP ke kelas tanpa sampel asli tidak memotong macro-F1
    present = cm.sum(-1) > 0
    tot = cm.sum((-2, -1))
    acc = np.where(tot > 0, tp.sum(-1) / np.maximum(tot, 1), np.nan)
    mf1 = np.where(present.any(-1), (f1 * present).sum(-1) / np.maximum(present.sum(-1), 1), np.nan)
    return acc, mf1


def muat_semua_prediksi(results_dir: Path) -> tuple[dict[tuple[str, int], pd.DataFrame], int]:
    """Muat predictions.csv untuk (metode, seed) yang tersedia."""
    data: dict[tuple[str, int], pd.DataFrame] = {}
    max_cls = -1
    for metode, grp in METODE_GRUP:
        for seed in TARGET_SEEDS:
            rname = nama_run(grp, seed)
            pp = results_dir / rname / "predictions.csv"
            if not pp.exists():
                continue
            df = pd.read_csv(pp)
            wajib = {"y_true", "y_pred", "n_frames", "subject", "fold"}
            if not wajib.issubset(df.columns):
                raise SystemExit(f"GALAT: Kolom wajib hilang di {pp}: {sorted(wajib - set(df.columns))}")
            max_cls = max(max_cls, int(df["y_true"].max()), int(df["y_pred"].max()))
            data[(metode, seed)] = df
    if not data:
        raise SystemExit(f"GALAT: Tidak ada predictions.csv ditemukan untuk A00/D01/D02 di {results_dir}")
    return data, max_cls + 1


def buat_tabel_per_seed(data: dict, C: int) -> pd.DataFrame:
    rows = []
    for seed in TARGET_SEEDS:
        row: dict[str, object] = {"seed": seed}
        for subset in SUBSETS:
            for metode, _ in METODE_GRUP:
                key = (metode, seed)
                if key not in data:
                    row[f"{metode}_{subset}_acc"] = np.nan
                    row[f"{metode}_{subset}_f1"] = np.nan
                    continue
                df = data[key]
                m = subset_mask(df["n_frames"].to_numpy(int), subset)
                cm = cm_of(df["y_true"].to_numpy(int)[m], df["y_pred"].to_numpy(int)[m], C)
                acc, mf1 = acc_f1_from_cm(cm)
                row[f"{metode}_{subset}_acc"] = round(float(acc) * 100.0, 3)
                row[f"{metode}_{subset}_f1"] = round(float(mf1) * 100.0, 3)
        rows.append(row)
    return pd.DataFrame(rows)


def buat_ringkasan_metode(tabel_seed: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for subset in SUBSETS:
        for metode, grp in METODE_GRUP:
            acc_s = tabel_seed[f"{metode}_{subset}_acc"].dropna()
            f1_s = tabel_seed[f"{metode}_{subset}_f1"].dropna()
            seeds_ada = tabel_seed.loc[acc_s.index, "seed"].astype(int).tolist()
            n = len(acc_s)
            rows.append(
                {
                    "subset": subset,
                    "metode": metode,
                    "grup": grp,
                    "n_seed": n,
                    "seed": ",".join(map(str, seeds_ada)),
                    "acc_mean": round(float(acc_s.mean()), 3) if n else np.nan,
                    "acc_sd_seed": round(float(acc_s.std(ddof=1)), 3) if n > 1 else np.nan,
                    "f1_mean": round(float(f1_s.mean()), 3) if n else np.nan,
                    "f1_sd_seed": round(float(f1_s.std(ddof=1)), 3) if n > 1 else np.nan,
                }
            )
    return pd.DataFrame(rows)


def kalimat_kesimpulan(x: str, y: str, metrik_label: str, subset: str, delta: float, lo: float, hi: float) -> str:
    """Aturan ketat: jangan klaim beda/unggul bila CI mencakup 0."""
    if lo <= 0.0 <= hi:
        return (
            f"[{subset} | {metrik_label}] Tidak ada perbedaan yang terukur antara {x} dan {y} "
            f"pada data ini (Δ = {delta:+.2f} poin, CI 95% [{lo:+.2f}, {hi:+.2f}])."
        )
    if delta > 0:
        arah = f"{x} lebih tinggi daripada {y} sebesar {abs(delta):.2f} poin"
    else:
        arah = f"{y} lebih tinggi daripada {x} sebesar {abs(delta):.2f} poin"
    return (
        f"[{subset} | {metrik_label}] {arah} pada 22 signer ini "
        f"(Δ = {x} - {y} = {delta:+.2f} poin, CI 95% [{lo:+.2f}, {hi:+.2f}])."
    )


def hitung_selisih_berpasangan(data: dict, C: int, n_boot: int, boot_seed: int) -> tuple[pd.DataFrame, list[str]]:
    """Hitung Δ = X - Y pada seed yang sama dengan bootstrap per signer (bukan per video)."""
    # Ambil daftar 22 signer unik dari run pertama
    contoh = next(iter(data.values()))
    signers = np.sort(contoh["subject"].unique().astype(int))
    S = len(signers)

    rng = np.random.default_rng(boot_seed)
    W = rng.multinomial(S, np.ones(S) / S, size=n_boot).astype(np.float64)
    ones = np.ones((1, S), dtype=np.float64)
    W_all = np.concatenate([ones, W], axis=0)  # indeks 0 = data asli; 1..n_boot = sampel bootstrap

    # Cache (metode, seed, subset) -> (acc_boot, f1_boot)
    cache: dict[tuple[str, int, str], tuple[np.ndarray, np.ndarray]] = {}

    def boot_metrik(metode: str, seed: int, subset: str) -> tuple[np.ndarray, np.ndarray]:
        ck = (metode, seed, subset)
        if ck not in cache:
            df = data[(metode, seed)]
            yt = df["y_true"].to_numpy(int)
            yp = df["y_pred"].to_numpy(int)
            nf = df["n_frames"].to_numpy(int)
            sub = df["subject"].to_numpy(int)
            m_sub = subset_mask(nf, subset)
            cms = np.stack([cm_of(yt[m_sub & (sub == s)], yp[m_sub & (sub == s)], C) for s in signers]).astype(np.float64)
            both = np.einsum("bs,sij->bij", W_all, cms)
            cache[ck] = acc_f1_from_cm(both)
        return cache[ck]

    rows = []
    kesimpulan = []
    for x, y in PASANGAN:
        common_seeds = [s for s in TARGET_SEEDS if (x, s) in data and (y, s) in data]
        if not common_seeds:
            continue
        for subset in SUBSETS:
            x_acc = np.mean([boot_metrik(x, s, subset)[0] for s in common_seeds], axis=0)
            y_acc = np.mean([boot_metrik(y, s, subset)[0] for s in common_seeds], axis=0)
            x_f1 = np.mean([boot_metrik(x, s, subset)[1] for s in common_seeds], axis=0)
            y_f1 = np.mean([boot_metrik(y, s, subset)[1] for s in common_seeds], axis=0)

            d_acc = 100.0 * (x_acc - y_acc)
            d_f1 = 100.0 * (x_f1 - y_f1)
            acc_lo, acc_hi = np.nanpercentile(d_acc[1:], [2.5, 97.5])
            f1_lo, f1_hi = np.nanpercentile(d_f1[1:], [2.5, 97.5])

            kal_acc = kalimat_kesimpulan(x, y, "Akurasi", subset, float(d_acc[0]), float(acc_lo), float(acc_hi))
            kal_f1 = kalimat_kesimpulan(x, y, "Macro-F1", subset, float(d_f1[0]), float(f1_lo), float(f1_hi))
            kesimpulan.append(kal_acc)
            kesimpulan.append(kal_f1)

            rows.append(
                {
                    "pasangan": f"{x} - {y}",
                    "subset": subset,
                    "n_seed": len(common_seeds),
                    "seed_cocok": ",".join(map(str, sorted(common_seeds))),
                    "acc_x": round(float(100.0 * x_acc[0]), 2),
                    "acc_y": round(float(100.0 * y_acc[0]), 2),
                    "acc_delta": round(float(d_acc[0]), 2),
                    "acc_ci_low": round(float(acc_lo), 2),
                    "acc_ci_high": round(float(acc_hi), 2),
                    "acc_ci_mencakup_0": bool(acc_lo <= 0.0 <= acc_hi),
                    "f1_x": round(float(100.0 * x_f1[0]), 2),
                    "f1_y": round(float(100.0 * y_f1[0]), 2),
                    "f1_delta": round(float(d_f1[0]), 2),
                    "f1_ci_low": round(float(f1_lo), 2),
                    "f1_ci_high": round(float(f1_hi), 2),
                    "f1_ci_mencakup_0": bool(f1_lo <= 0.0 <= f1_hi),
                }
            )
    return pd.DataFrame(rows), kesimpulan


def jalankan_duration_check(df_ref: pd.DataFrame, max_depth: int) -> dict:
    """Uji seberapa besar informasi kelas yang terkandung HANYA dari panjang durasi n_frames."""
    if max_depth > 6:
        raise SystemExit("GALAT: --tree-depth tidak boleh lebih dari 6.")
    X = df_ref[["n_frames"]].to_numpy(dtype=float)
    y = df_ref["y_true"].to_numpy(int)
    fold = df_ref["fold"].to_numpy(int)
    n_classes = int(y.max()) + 1

    preds = np.zeros_like(y)
    fold_accs, fold_f1s = [], []
    for f in sorted(np.unique(fold)):
        tr = fold != f
        te = fold == f
        clf = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
        clf.fit(X[tr], y[tr])
        yp = clf.predict(X[te])
        preds[te] = yp
        fold_accs.append(accuracy_score(y[te], yp) * 100.0)
        fold_f1s.append(f1_score(y[te], yp, average="macro", zero_division=0) * 100.0)

    pooled_acc = accuracy_score(y, preds) * 100.0
    pooled_f1 = f1_score(y, preds, average="macro", zero_division=0) * 100.0
    counts = np.bincount(y, minlength=n_classes)
    maj_acc = (counts.max() / len(y)) * 100.0
    rand_acc = 100.0 / n_classes
    return {
        "max_depth": max_depth,
        "n_video": len(y),
        "n_classes": n_classes,
        "tree_acc_mean_fold": round(float(np.mean(fold_accs)), 2),
        "tree_acc_sd_fold": round(float(np.std(fold_accs, ddof=1)), 2),
        "tree_f1_mean_fold": round(float(np.mean(fold_f1s)), 2),
        "tree_acc_pooled": round(float(pooled_acc), 2),
        "tree_f1_pooled": round(float(pooled_f1), 2),
        "tebakan_acak_pct": round(float(rand_acc), 2),
        "kelas_mayoritas_pct": round(float(maj_acc), 2),
    }


def buat_grafik_nlt30(ringkasan: pd.DataFrame, out_path: Path) -> None:
    sub = ringkasan[ringkasan["subset"] == "N<30"].copy()
    sub = sub.set_index("metode").reindex(["pad", "dup", "interp"]).reset_index()
    x = np.arange(len(sub))
    vals = sub["acc_mean"].to_numpy(float)
    sds = sub["acc_sd_seed"].fillna(0.0).to_numpy(float)
    n_seeds = sub["n_seed"].astype(int).tolist()

    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    colors = ["#4c78a8", "#54a24b", "#f58518"]
    bars = ax.bar(x, vals, yerr=sds, capsize=5, width=0.52, color=colors, alpha=0.9)
    for b, v, sd, ns in zip(bars, vals, sds, n_seeds):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + sd + 0.25,
            f"{v:.2f}% ± {sd:.2f}\n({ns} seed)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(["pad\n(A00_m11_reference)", "dup\n(D01_m11_dup)", "interp\n(D02_m11_interp)"])
    lo_y = max(80.0, float(np.nanmin(vals - sds)) - 3.0)
    hi_y = min(100.0, float(np.nanmax(vals + sds)) + 3.0)
    ax.set_ylim(lo_y, hi_y)
    ax.set_ylabel("Akurasi Subset N < 30 (%) ± SD antar seed")
    ax.set_title("Perbandingan Strategi Penanganan Video Pendek (N < 30)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Laporan perbandingan adil pad vs dup vs interp untuk video pendek N<30.")
    ap.add_argument("--results-dir", type=Path, default=RESULTS)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--boot-seed", type=int, default=0)
    ap.add_argument("--duration-check", action="store_true", help="Uji prediksi kelas hanya dari n_frames (Decision Tree depth <= 6).")
    ap.add_argument("--tree-depth", type=int, default=5, help="Kedalaman maksimum Decision Tree (<= 6).")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    data, C = muat_semua_prediksi(args.results_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t_seed = buat_tabel_per_seed(data, C)
    t_ring = buat_ringkasan_metode(t_seed)
    t_pair, kesimpulan = hitung_selisih_berpasangan(data, C, args.n_boot, args.boot_seed)

    t_seed.to_csv(args.out_dir / "tabel_per_seed.csv", index=False)
    t_ring.to_csv(args.out_dir / "ringkasan_metode.csv", index=False)
    t_pair.to_csv(args.out_dir / "selisih_berpasangan.csv", index=False)

    blok = []
    blok.append("=== 1. TABEL PER SEED (gabungan semua fold per run, %) ===")
    blok.append(t_seed.to_string(index=False))
    blok.append("\n=== 2. RINGKASAN METODE (mean ± SD antar seed, %) ===")
    blok.append(t_ring.to_string(index=False))
    blok.append(f"\n=== 3. SELISIH BERPASANGAN (bootstrap per signer, n_boot={args.n_boot}, seed cocok saja) ===")
    blok.append(t_pair.to_string(index=False))
    blok.append("\n=== 4. KESIMPULAN OTOMATIS ===")
    blok.extend(kesimpulan)

    if args.duration_check:
        ref_key = ("pad", 42) if ("pad", 42) in data else next(iter(data))
        dc = jalankan_duration_check(data[ref_key], args.tree_depth)
        blok.append("\n=== 5. PEMERIKSAAN INFORMASI DURASI SAJA (DecisionTree max_depth=" + str(dc["max_depth"]) + ") ===")
        blok.append(
            f"Prediksi kelas HANYA dari n_frames (5-fold): "
            f"Akurasi mean fold = {dc['tree_acc_mean_fold']:.2f}% ± {dc['tree_acc_sd_fold']:.2f}% "
            f"(pooled = {dc['tree_acc_pooled']:.2f}%), "
            f"Macro-F1 mean fold = {dc['tree_f1_mean_fold']:.2f}% (pooled = {dc['tree_f1_pooled']:.2f}%)."
        )
        blok.append(
            f"Pembanding: tebakan acak (1/{dc['n_classes']}) = {dc['tebakan_acak_pct']:.2f}%, "
            f"kelas mayoritas = {dc['kelas_mayoritas_pct']:.2f}%."
        )

    teks = "\n".join(blok)
    (args.out_dir / "laporan.txt").write_text(teks, encoding="utf-8")
    print(teks)

    if not args.no_plot:
        p_png = args.out_dir / "grafik_akurasi_Nlt30.png"
        buat_grafik_nlt30(t_ring, p_png)
        print(f"\nGrafik disimpan di: {p_png}")
    print(f"Semua laporan disimpan di: {args.out_dir}")


if __name__ == "__main__":
    main()
