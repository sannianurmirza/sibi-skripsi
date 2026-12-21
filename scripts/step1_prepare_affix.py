r"""
Tahap 1 Pipeline Affix (18 Kelas Imbuhan SIBI):
  Audit OpenCV -> Pembersihan Duplikat (rep--) & Sampel Ekstrem (min=10, max=90) ->
  Normalisasi Indeks 30 Timestep (pad + frame_mask) -> Split 5-Fold Signer-Independent.

Non-destruktif: TIDAK mengubah/menghapus berkas apa pun di data/affix/.
Seluruh keluaran disimpan terisolasi di output_affix/:
  - manifest_affix_raw.csv     : audit seluruh video mentah (3.970 baris)
  - removed_samples_affix.csv  : daftar video yang dikeluarkan beserta alasannya
  - selected_videos.csv        : siap langsung dipakai oleh scripts/preprocessing.py
  - ringkasan_per_affix.csv    : statistik lengkap per 18 kelas imbuhan
  - ringkasan_tahap1_affix.txt : laporan audit lengkap (volume, fold, 0% kebocoran signer)

Contoh menjalankan:
  .\.venv\Scripts\python.exe scripts/step1_prepare_affix.py
  .\.venv\Scripts\python.exe scripts/step1_prepare_affix.py --max-per-class 110 --output-dir output_affix_110
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

BASE = Path(r"C:\Users\PENS\Documents\nia\skripshy")
SCRIPTS_DIR = BASE / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from normalisasi_30_frame import TARGET, normalize_indices

DEFAULT_INPUT = BASE / "data" / "affix"
DEFAULT_OUT = BASE / "output_affix"
DEFAULT_KATA_CSV = BASE / "data" / "data fix dipakai" / "kata_final" / "selected_videos.csv"
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}

# Pola standar: subject-1-affix-an-rep-1.mp4 | duplikat double-hyphen: subject-3-affix-di-rep--9.mp4
NAME_RE = re.compile(r"^subject-(\d+)-affix-([a-zA-Z0-9_]+)-rep-(-?\d+)\.", re.IGNORECASE)


def inspect_video_actual(path: Path) -> tuple[bool, int, int, int, float]:
    """Hitung jumlah frame aktual terbaca dengan cap.grab() (lebih andal dari metadata)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return False, 0, 0, 0, 0.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    ok = (n > 0) and (w > 0) and (h > 0) and (fps > 0)
    return ok, n, w, h, round(fps, 2)


def select_round_robin(df: pd.DataFrame, max_per_class: int, seed: int) -> pd.DataFrame:
    """Opsional undersampling round-robin antar-signer per kelas (sama dengan select_and_split.py)."""
    rng = random.Random(seed)
    picked = []
    for _, g in df.groupby("label", sort=True):
        if len(g) <= max_per_class:
            picked.append(g)
            continue
        by_subj = defaultdict(list)
        for i, s in zip(g.index, g["subject"]):
            by_subj[int(s)].append(i)
        subjects = sorted(by_subj)
        rng.shuffle(subjects)
        for s in subjects:
            rng.shuffle(by_subj[s])
        chosen = []
        while len(chosen) < max_per_class:
            progressed = False
            for s in subjects:
                if by_subj[s] and len(chosen) < max_per_class:
                    chosen.append(by_subj[s].pop())
                    progressed = True
            if not progressed:
                break
        picked.append(g.loc[chosen])
    return pd.concat(picked).sort_index()


def assign_folds(df: pd.DataFrame, n_folds: int, seed: int, kata_csv: Path | None) -> tuple[pd.DataFrame, str]:
    """Tetapkan fold berbasis signer; bila kata_csv tersedia, samakan peta signer->fold agar siap gabung 47 kelas."""
    df = df.copy()
    if kata_csv is not None and kata_csv.exists():
        kdf = pd.read_csv(kata_csv)
        s2f = kdf.groupby("subject")["fold"].first().to_dict()
        affix_subjs = set(df["subject"].unique().tolist())
        if affix_subjs.issubset(set(s2f.keys())):
            df["fold"] = df["subject"].map(s2f).astype(int)
            return df, f"diselaraskan dengan peta signer->fold dataset kata ({kata_csv.name})"

    df["fold"] = -1
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for f, (_, test_idx) in enumerate(sgkf.split(df, df["label"], groups=df["subject"])):
        df.iloc[test_idx, df.columns.get_loc("fold")] = f
    return df, f"StratifiedGroupKFold baru (n_splits={n_folds}, seed={seed})"


def main() -> None:
    ap = argparse.ArgumentParser(description="Tahap 1 Affix: Audit, pembersihan, normalisasi 30 frame, dan 5-fold split.")
    ap.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--min-frames", type=int, default=10, help="Batas bawah panjang klip valid (default 10).")
    ap.add_argument("--max-frames", type=int, default=90, help="Batas atas panjang klip valid (default 90).")
    ap.add_argument("--keep-double-hyphen", action="store_true", help="Jangan buang file duplikat rep--<k>.")
    ap.add_argument("--max-per-class", type=int, default=None, help="Opsional batas video per kelas (default: pakai semua).")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-match-kata-folds", action="store_true", help="Buat split StratifiedGroupKFold baru (tidak menyamakan fold kata).")
    ap.add_argument("--kata-csv", type=Path, default=DEFAULT_KATA_CSV)
    args = ap.parse_args()

    if not args.input_dir.exists():
        raise SystemExit(f"Folder input affix tidak ditemukan: {args.input_dir}")

    vids = sorted(p for p in args.input_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXT)
    if not vids:
        raise SystemExit(f"Tidak ada file video ditemukan di: {args.input_dir}")

    print(f"=== TAHAP 1 AFFIX: AUDIT {len(vids)} VIDEO DI {args.input_dir} ===")
    t0 = time.time()
    raw_rows = []

    for k, p in enumerate(vids, 1):
        rel = p.relative_to(args.input_dir)
        label = rel.parts[0]
        m = NAME_RE.match(p.name)
        is_double_hyphen = "rep--" in p.name.lower()
        subj = int(m.group(1)) if m else -1
        rep = int(m.group(3)) if m else -1

        ok, n_frames, w, h, fps = inspect_video_actual(p)
        reasons = []
        if not ok:
            reasons.append("corrupt_or_unreadable")
        if subj < 0:
            reasons.append("invalid_filename")
        if is_double_hyphen and not args.keep_double_hyphen:
            reasons.append("duplicate_rep_double_hyphen")
        if ok and n_frames < args.min_frames:
            reasons.append(f"too_short(<{args.min_frames})")
        if ok and n_frames > args.max_frames:
            reasons.append(f"too_long(>{args.max_frames})")

        raw_rows.append(
            {
                "final_filepath": str(p.resolve()),
                "relative_path": str(rel).replace("\\", "/"),
                "filename": p.name,
                "label": label,
                "subject": subj,
                "rep": rep,
                "n_frames": n_frames,
                "width": w,
                "height": h,
                "fps": fps,
                "valid_video": ok,
                "keep": len(reasons) == 0,
                "remove_reason": ";".join(reasons),
            }
        )
        if k % 500 == 0 or k == len(vids):
            print(f"  Audit {k:>4}/{len(vids)} ({time.time() - t0:.1f} dtk)")

    raw_df = pd.DataFrame(raw_rows)
    removed_df = raw_df[~raw_df["keep"]].copy().reset_index(drop=True)
    clean_df = raw_df[raw_df["keep"]].copy().reset_index(drop=True)

    # Opsional undersampling jika --max-per-class diberikan
    before_sel = len(clean_df)
    if args.max_per_class is not None:
        clean_df = select_round_robin(clean_df, args.max_per_class, args.seed).reset_index(drop=True)

    # Normalisasi indeks -> 30 timestep (mode pad + frame_mask agar tracking MediaPipe utuh)
    indices_col, mask_col, nvalid_col = [], [], []
    for nf in clean_df["n_frames"].to_numpy(int):
        idx, fm = normalize_indices(int(nf), target=TARGET, short_mode="pad")
        indices_col.append(json.dumps(idx.tolist()))
        mask_col.append(json.dumps(fm.astype(int).tolist()))
        nvalid_col.append(int(fm.sum()))
    clean_df["n_valid"] = nvalid_col
    clean_df["indices"] = indices_col
    clean_df["frame_mask"] = mask_col

    # Split 5-Fold Signer-Independent
    kata_ref = None if args.no_match_kata_folds else args.kata_csv
    clean_df, fold_method = assign_folds(clean_df, args.n_folds, args.seed, kata_ref)

    # Verifikasi 0% kebocoran signer & kelengkapan 18 kelas di setiap fold
    n_classes = clean_df["label"].nunique()
    seen_subjects: set[int] = set()
    fold_lines = []
    for f in sorted(clean_df["fold"].unique()):
        gf = clean_df[clean_df["fold"] == f]
        subjs_f = set(gf["subject"].unique().tolist())
        assert not (seen_subjects & subjs_f), f"BOCOR SIGNER di fold {f}!"
        seen_subjects |= subjs_f
        assert gf["label"].nunique() == n_classes, f"Fold {f} tidak memuat semua {n_classes} kelas!"
        fold_lines.append(
            f"  Fold {f}: {len(gf):>4} video | {len(subjs_f)} signer {sorted(subjs_f)} "
            f"| kelas={gf['label'].nunique()}/{n_classes} | N<30={(gf['n_frames'] < 30).mean():.1%}"
        )

    # Ringkasan per kelas affix
    per_cls = []
    for lbl, g_raw in raw_df.groupby("label", sort=True):
        g_cln = clean_df[clean_df["label"] == lbl]
        per_cls.append(
            {
                "kelas": lbl,
                "video_awal": len(g_raw),
                "dibuang": len(g_raw) - len(g_cln),
                "video_final": len(g_cln),
                "n_signer": g_cln["subject"].nunique(),
                "frame_min": int(g_cln["n_frames"].min()),
                "frame_med": round(float(g_cln["n_frames"].median()), 1),
                "frame_mean": round(float(g_cln["n_frames"].mean()), 2),
                "frame_max": int(g_cln["n_frames"].max()),
                "n_short_lt30": int((g_cln["n_frames"] < 30).sum()),
                "pct_short_lt30": round(float((g_cln["n_frames"] < 30).mean() * 100.0), 1),
            }
        )
    per_cls_df = pd.DataFrame(per_cls)

    # Simpan seluruh berkas audit & selected_videos.csv
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_df.to_csv(args.output_dir / "manifest_affix_raw.csv", index=False)
    removed_df.to_csv(args.output_dir / "removed_samples_affix.csv", index=False)
    per_cls_df.to_csv(args.output_dir / "ringkasan_per_affix.csv", index=False)

    sel_cols = [
        "final_filepath", "relative_path", "label", "subject", "rep", "fold",
        "n_frames", "n_valid", "width", "height", "fps", "indices", "frame_mask",
    ]
    sel_csv = args.output_dir / "selected_videos.csv"
    clean_df[sel_cols].to_csv(sel_csv, index=False)

    # Susun laporan teks
    reason_counts = removed_df["remove_reason"].value_counts().to_dict()
    res_counts = clean_df.groupby(["width", "height"]).size().to_dict()
    nf_all = clean_df["n_frames"]
    report_lines = [
        "=== RINGKASAN TAHAP 1 DATASET AFFIX (18 KELAS IMBUHAN SIBI) ===",
        f"Folder sumber          : {args.input_dir}",
        f"Total video awal       : {len(raw_df)}",
        f"Video dibuang          : {len(removed_df)} -> {reason_counts}",
        f"Video bersih           : {before_sel}" + (f" -> sesudah max-per-class={args.max_per_class}: {len(clean_df)}" if args.max_per_class else ""),
        f"Jumlah kelas / signer  : {n_classes} kelas / {clean_df['subject'].nunique()} signer (0% kebocoran antar-fold)",
        f"Metode split fold      : {fold_method}",
        f"Resolusi bersih        : {res_counts}",
        f"Durasi frame bersih    : min={int(nf_all.min())}, med={nf_all.median():.1f}, mean={nf_all.mean():.2f}, sd={nf_all.std(ddof=1):.2f}, maks={int(nf_all.max())}",
        f"Komposisi durasi       : N<30={(nf_all < 30).sum()} ({(nf_all < 30).mean():.2%}) | N=30={(nf_all == 30).sum()} | N>30={(nf_all > 30).sum()}",
        "",
        "Pembagian 5-Fold Signer-Independent:",
        *fold_lines,
        "",
        "Langkah berikutnya (Tahap 2 — Ekstraksi MediaPipe Holistic):",
        f"  .\\.venv\\Scripts\\python.exe scripts/preprocessing.py --selected-csv {sel_csv} --output-dir features_affix --api legacy",
    ]
    report_txt = "\n".join(report_lines)
    (args.output_dir / "ringkasan_tahap1_affix.txt").write_text(report_txt, encoding="utf-8")

    print("\n" + report_txt)
    print(f"\nSeluruh berkas Tahap 1 tersimpan di: {args.output_dir}")


if __name__ == "__main__":
    main()
