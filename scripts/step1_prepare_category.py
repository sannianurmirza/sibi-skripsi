r"""
Tahap 1 Pipeline Kategori SIBI (Alphabet 26 Kelas / Number 41 Kelas):
  Audit OpenCV -> Deteksi Duplikat Cerdas & Filter Panjang Ekstrem (min=10, max=90) ->
  Normalisasi Indeks 30 Timestep (pad + frame_mask) -> Split 5-Fold Signer-Independent
  (diselaraskan dengan peta 22 signer->fold dataset Kata & Affix).

Non-destruktif: TIDAK mengubah/menghapus berkas apa pun di data/<category>/.
Penanganan anomali nama file yang ditemukan saat audit:
  - Typo 'sep-' pada alphabet/s (subject-11): rekaman unik valid -> DIPERTAHANKAN.
  - Typo 'rep--' pada alphabet/number: hanya dibuang bila ada file saudara dengan
    (label, subject, rep) identik (duplikat sejati); bila unik -> DIPERTAHANKAN.

Seluruh keluaran disimpan terisolasi di output_<category>/:
  - manifest_<category>_raw.csv
  - removed_samples_<category>.csv
  - selected_videos.csv        (siap langsung dipakai scripts/preprocessing.py)
  - ringkasan_per_<category>.csv
  - ringkasan_tahap1_<category>.txt

Contoh menjalankan:
  .\.venv\Scripts\python.exe scripts/step1_prepare_category.py --category alphabet
  .\.venv\Scripts\python.exe scripts/step1_prepare_category.py --category number
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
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

DEFAULT_KATA_CSV = BASE / "data" / "data fix dipakai" / "kata_final" / "selected_videos.csv"
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}

# Menerima pola standar subject-<id>-<cat>-<lbl>-rep-<k>.mp4 serta typo sep- / rep--
NAME_RE = re.compile(
    r"^subject-(\d+)-([a-zA-Z]+)-([a-zA-Z0-9_]+)-(?:rep|sep)(-+)(\d+)\.",
    re.IGNORECASE,
)


def inspect_video_actual(path: Path) -> tuple[bool, int, int, int, float]:
    """Hitung jumlah frame aktual terbaca dengan cap.grab() (lebih andal dari header)."""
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


def assign_folds(df: pd.DataFrame, n_folds: int, seed: int, kata_csv: Path | None) -> tuple[pd.DataFrame, str]:
    df = df.copy()
    if kata_csv is not None and kata_csv.exists():
        kdf = pd.read_csv(kata_csv)
        s2f = kdf.groupby("subject")["fold"].first().to_dict()
        subjs = set(df["subject"].unique().tolist())
        if subjs.issubset(set(s2f.keys())):
            df["fold"] = df["subject"].map(s2f).astype(int)
            return df, f"diselaraskan dengan peta signer->fold dataset kata ({kata_csv.name})"

    df["fold"] = -1
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for f, (_, test_idx) in enumerate(sgkf.split(df, df["label"], groups=df["subject"])):
        df.iloc[test_idx, df.columns.get_loc("fold")] = f
    return df, f"StratifiedGroupKFold baru (n_splits={n_folds}, seed={seed})"


def main() -> None:
    ap = argparse.ArgumentParser(description="Tahap 1 Kategori SIBI (alphabet/number): Audit, pembersihan, 30 frame, 5-fold.")
    ap.add_argument("--category", required=True, choices=["alphabet", "number", "affix"])
    ap.add_argument("--input-dir", type=Path, default=None)
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--min-frames", type=int, default=10)
    ap.add_argument("--max-frames", type=int, default=90)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-match-kata-folds", action="store_true")
    ap.add_argument("--kata-csv", type=Path, default=DEFAULT_KATA_CSV)
    args = ap.parse_args()

    cat = args.category
    in_dir = args.input_dir or (BASE / "data" / cat)
    out_dir = args.output_dir or (BASE / f"output_{cat}")

    if not in_dir.exists():
        raise SystemExit(f"Folder input tidak ditemukan: {in_dir}")

    vids = sorted(p for p in in_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXT)
    if not vids:
        raise SystemExit(f"Tidak ada file video ditemukan di: {in_dir}")

    # Pra-indeks (label, subject, rep) untuk membedakan typo unik vs duplikat sejati
    key_counts: Counter[tuple[str, int, int]] = Counter()
    parsed = []
    for p in vids:
        rel = p.relative_to(in_dir)
        label = rel.parts[0]
        m = NAME_RE.match(p.name)
        subj = int(m.group(1)) if m else -1
        hyphens = m.group(4) if m else "-"
        rep = int(m.group(5)) if m else -1
        is_double = len(hyphens) > 1
        if subj >= 0 and rep >= 0:
            key_counts[(label, subj, rep)] += 1
        parsed.append((p, rel, label, subj, rep, is_double))

    print(f"=== TAHAP 1 {cat.upper()}: AUDIT {len(vids)} VIDEO DI {in_dir} ===")
    t0 = time.time()
    raw_rows = []

    for k, (p, rel, label, subj, rep, is_double) in enumerate(parsed, 1):
        ok, n_frames, w, h, fps = inspect_video_actual(p)
        reasons = []
        if not ok:
            reasons.append("corrupt_or_unreadable")
        if subj < 0:
            reasons.append("invalid_filename")
        # Hanya buang double-hyphen jika benar-benar punya saudara duplikat (label, subject, rep)
        if is_double and key_counts[(label, subj, rep)] > 1:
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

    # Normalisasi indeks -> 30 timestep (mode pad + frame_mask)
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

    # Verifikasi 0% kebocoran signer & kelengkapan kelas per fold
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

    # Ringkasan per kelas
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

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_df.to_csv(out_dir / f"manifest_{cat}_raw.csv", index=False)
    removed_df.to_csv(out_dir / f"removed_samples_{cat}.csv", index=False)
    per_cls_df.to_csv(out_dir / f"ringkasan_per_{cat}.csv", index=False)

    sel_cols = [
        "final_filepath", "relative_path", "label", "subject", "rep", "fold",
        "n_frames", "n_valid", "width", "height", "fps", "indices", "frame_mask",
    ]
    sel_csv = out_dir / "selected_videos.csv"
    clean_df[sel_cols].to_csv(sel_csv, index=False)

    reason_counts = removed_df["remove_reason"].value_counts().to_dict() if len(removed_df) else {}
    n_short = int((clean_df["n_frames"] < 30).sum())
    report_lines = [
        f"=== RINGKASAN TAHAP 1 {cat.upper()} ({n_classes} KELAS SIBI) ===",
        f"Folder sumber      : {in_dir} (TIDAK DIMODIFIKASI)",
        f"Total video mentah : {len(raw_df)}",
        f"Dibuang            : {len(removed_df)} -> {reason_counts}",
        f"Video bersih final : {len(clean_df)}",
        f"Jumlah kelas       : {n_classes}",
        f"Jumlah signer      : {clean_df['subject'].nunique()} (ID {clean_df['subject'].min()}..{clean_df['subject'].max()})",
        f"Panjang frame      : min={clean_df['n_frames'].min()}, med={clean_df['n_frames'].median():.1f}, "
        f"mean={clean_df['n_frames'].mean():.2f}, max={clean_df['n_frames'].max()}",
        f"Video pendek N<30  : {n_short} ({n_short / len(clean_df):.2%})",
        f"Metode 5-fold      : {fold_method}",
        "Distribusi 5-fold (0% kebocoran signer):",
        *fold_lines,
        f"\nSiap untuk Tahap 2 (MediaPipe Holistic):",
        f"  $env:GLOG_minloglevel=\"2\"",
        f"  .\\.venv\\Scripts\\python.exe scripts/preprocessing.py --selected-csv output_{cat}/selected_videos.csv --output-dir features_{cat} --api legacy",
    ]
    report_txt = "\n".join(report_lines)
    (out_dir / f"ringkasan_tahap1_{cat}.txt").write_text(report_txt, encoding="utf-8")
    print("\n" + report_txt)


if __name__ == "__main__":
    main()
