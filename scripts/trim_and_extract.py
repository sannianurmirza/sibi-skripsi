r"""
Tahap 2 (Dengan Pemotongan Awalan & Akhiran Otomatis):
  Ekstraksi MediaPipe Holistic (legacy 0.10.21) + Trim Otomatis Frame Diam Awal/Akhir ->
  Sampling 30 Timestep dari Rentang Aktif Tangan -> features_345.npz & meta.json.

Cara kerja per video (non-destruktif terhadap folder data/):
  1. Memproses seluruh frame asli video secara berurutan lewat MediaPipe Holistic.
  2. Mendeteksi frame pertama s.d. terakhir yang memuat tangan (kiri atau kanan),
     membuang blip 1-frame terisolasi di tepi (gap > 5 frame), dengan margin
     opsional (--margin 0 default: tepat dari frame pertama hingga terakhir tangan
     terdeteksi, setara karakteristik dataset kata_final).
  3. Men-sampling tepat 30 timestep dari rentang aktif [t_start .. t_end]
     memakai normalize_indices(n_trim, target=30, short_mode="pad").
  4. Menyimpan cache secara atomik per video di <output-dir>/cache/<uid>.npz
     (aman di-Ctrl+C & otomatis resume tanpa file korup).

Output 100% kompatibel dengan preprocess_features.py, make_short_variants.py,
train_multimodal_attention.py, run_category_5seed.py, dan export_inference_bundle.py.

Contoh perintah:
  $env:GLOG_minloglevel="2"
  .\.venv\Scripts\python.exe scripts/trim_and_extract.py --selected-csv output_alphabet/selected_videos.csv --output-dir features_alphabet
  .\.venv\Scripts\python.exe scripts/trim_and_extract.py --selected-csv output_number/selected_videos.csv --output-dir features_number
  .\.venv\Scripts\python.exe scripts/trim_and_extract.py --selected-csv output_affix/selected_videos.csv --output-dir features_affix
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path, PureWindowsPath

import cv2
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = BASE / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from normalisasi_30_frame import TARGET, normalize_indices
from preprocessing import (
    COMPONENTS,
    FPS_TS,
    N_FEAT,
    N_POSE,
    SLICES,
    LegacyDetector,
    get_lips_indices,
    resolve_path,
)


def compute_trim_bounds(
    has_hand: np.ndarray,
    margin: int = 0,
    min_len: int = 6,
    blip_gap: int = 5,
) -> tuple[int, int, bool]:
    """Cari rentang [t_start, t_end] inklusif berbasis keberadaan tangan.

    Return (t_start, t_end, trimmed_ok).
    Jika tangan terdeteksi < 2 frame, fallback ke seluruh klip [0, N-1].
    """
    N = len(has_hand)
    if N <= min_len:
        return 0, N - 1, False

    idx = np.where(has_hand)[0]
    if len(idx) < 2:
        return 0, N - 1, False

    # Buang 1-frame false-positive terisolasi di ujung awal / akhir
    first_i, last_i = 0, len(idx) - 1
    while last_i - first_i >= 2 and (idx[first_i + 1] - idx[first_i]) > blip_gap:
        first_i += 1
    while last_i - first_i >= 2 and (idx[last_i] - idx[last_i - 1]) > blip_gap:
        last_i -= 1

    t_start = max(0, int(idx[first_i]) - margin)
    t_end = min(N - 1, int(idx[last_i]) + margin)

    # Pastikan panjang minimal min_len frame
    cur_len = t_end - t_start + 1
    if cur_len < min_len:
        need = min_len - cur_len
        add_l = need // 2
        add_r = need - add_l
        t_start = max(0, t_start - add_l)
        t_end = min(N - 1, t_end + add_r)
        if t_end - t_start + 1 < min_len:
            if t_start == 0:
                t_end = min(N - 1, min_len - 1)
            else:
                t_start = max(0, N - min_len)

    return t_start, t_end, True


def process_video_trimmed(
    path: Path,
    det_factory,
    margin: int = 0,
    min_len: int = 6,
    size: int | None = None,
):
    """Proses seluruh frame video, potong awalan/akhiran diam, lalu sampling ke 30 timestep."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Gagal membuka video: {path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if size and width != height:
        cap.release()
        raise RuntimeError(f"--size hanya untuk video persegi, ini {width}x{height}")

    det = det_factory()
    vecs: list[np.ndarray] = []
    comps: list[np.ndarray] = []
    viss: list[np.ndarray] = []

    try:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if size:
                frame = cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            r = det.detect(rgb, int(i * 1000 / FPS_TS))
            vec = np.zeros(N_FEAT, dtype=np.float32)
            cm = np.zeros(4, dtype=np.uint8)
            vs = np.zeros(N_POSE, dtype=np.float32)
            for c, (key, name) in enumerate(zip(["left", "right", "pose", "lips"], COMPONENTS)):
                if r[key] is not None:
                    a, b = SLICES[name]
                    vec[a:b] = r[key].reshape(-1)
                    cm[c] = 1
            if r["pose_vis"] is not None:
                vs = r["pose_vis"].astype(np.float32)
            vecs.append(vec)
            comps.append(cm)
            viss.append(vs)
            i += 1
    finally:
        cap.release()
        det.close()

    n_raw = len(vecs)
    if n_raw == 0:
        raise RuntimeError(f"Video tidak memiliki frame terbaca: {path}")

    vecs_arr = np.stack(vecs, axis=0)      # (n_raw, 345)
    comps_arr = np.stack(comps, axis=0)    # (n_raw, 4)
    viss_arr = np.stack(viss, axis=0)      # (n_raw, 33)

    has_hand = (comps_arr[:, 0] == 1) | (comps_arr[:, 1] == 1)
    t_start, t_end, trimmed_ok = compute_trim_bounds(has_hand, margin=margin, min_len=min_len)
    n_trim = t_end - t_start + 1

    # Sampling 30 timestep dari rentang aktif [t_start .. t_end]
    rel_idx, fmask = normalize_indices(n_trim, target=TARGET, short_mode="pad")
    X = np.zeros((TARGET, N_FEAT), dtype=np.float32)
    comp = np.zeros((TARGET, 4), dtype=np.uint8)
    vis = np.zeros((TARGET, N_POSE), dtype=np.float32)

    for t, r_idx in enumerate(rel_idx):
        if r_idx < 0:
            continue
        abs_i = t_start + int(r_idx)
        X[t] = vecs_arr[abs_i]
        comp[t] = comps_arr[abs_i]
        vis[t] = viss_arr[abs_i]

    return (
        X,
        comp,
        vis,
        fmask.astype(np.uint8),
        width,
        height,
        n_raw,
        n_trim,
        t_start,
        t_end,
        int(trimmed_ok),
    )


def save_npz_atomic(target: Path, **arrays) -> None:
    """Simpan .npz secara atomik agar Ctrl+C / mati listrik tidak meninggalkan file korup."""
    tmp = target.with_name(target.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, target)


def main() -> None:
    ap = argparse.ArgumentParser(description="Ekstraksi MediaPipe Holistic + Trim Awalan/Akhiran -> (N,30,345).")
    ap.add_argument("--selected-csv", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--video-root", type=Path, default=None)
    ap.add_argument("--margin", type=int, default=0, help="Margin frame sebelum/sesudah tangan terdeteksi (default 0 = tepat rentang aktif tangan).")
    ap.add_argument("--min-len", type=int, default=6, help="Panjang minimal setelah trim (default 6).")
    ap.add_argument("--min-conf", type=float, default=0.5)
    ap.add_argument("--size", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="Proses N video pertama saja (uji coba).")
    ap.add_argument("--overwrite", action="store_true", help="Abaikan cache, proses ulang.")
    a = ap.parse_args()

    df = pd.read_csv(a.selected_csv)
    need_cols = {"final_filepath", "label", "subject", "fold", "n_frames"}
    if not need_cols.issubset(df.columns):
        raise SystemExit(f"Kolom kurang di CSV: {sorted(need_cols - set(df.columns))}")
    if a.limit:
        df = df.head(a.limit).reset_index(drop=True)

    lips = get_lips_indices()
    factory = lambda: LegacyDetector(lips, a.min_conf)
    try:
        import mediapipe as mp
        mp_version = mp.__version__
    except Exception:
        mp_version = "n/a"

    print(
        f"MediaPipe {mp_version} | api=legacy | TRIM_IDLE=ON (margin={a.margin}, min_len={a.min_len}) "
        f"| video={len(df)} | out={a.output_dir}"
    )

    cache = a.output_dir / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    # Bersihkan file .tmp.npz sisa jika sebelumnya terputus
    for tmpf in cache.glob("*.tmp.npz"):
        try:
            tmpf.unlink()
        except OSError:
            pass

    ok_rows, failed = [], []
    t0 = time.time()
    n_cached = 0
    n_computed = 0

    for k, (i, row) in enumerate(df.iterrows(), 1):
        uid = f"{row['label']}__{PureWindowsPath(str(row['final_filepath'])).stem}"
        cfile = cache / f"{uid}.npz"
        try:
            if cfile.exists() and not a.overwrite:
                ok_rows.append((i, cfile))
                n_cached += 1
            else:
                path = resolve_path(row, a.video_root)
                X, comp, vis, fm, w, h, n_raw, n_trim, ts, te, tok = process_video_trimmed(
                    path, factory, margin=a.margin, min_len=a.min_len, size=a.size
                )
                save_npz_atomic(
                    cfile,
                    X=X, comp=comp, vis=vis, fmask=fm,
                    width=w, height=h, n_raw=n_raw, n_trim=n_trim,
                    trim_start=ts, trim_end=te, trimmed_ok=tok,
                )
                ok_rows.append((i, cfile))
                n_computed += 1
        except Exception as e:
            failed.append({"filepath": row["final_filepath"], "error": str(e)})

        if k % 25 == 0 or k == len(df):
            el = time.time() - t0
            rate = el / max(n_computed, 1) if n_computed > 0 else 0.0
            rem_min = ((len(df) - k) * rate) / 60.0 if n_computed > 0 else 0.0
            print(
                f"{k:>4}/{len(df)} | baru={n_computed} cache={n_cached} "
                f"| {rate:.2f} dtk/video | sisa ~{rem_min:.1f} mnt | gagal: {len(failed)}"
            )

    if failed:
        pd.DataFrame(failed).to_csv(a.output_dir / "failed_videos.csv", index=False)
    if not ok_rows:
        raise SystemExit("Tidak ada video yang berhasil diekstrak. Lihat failed_videos.csv")

    # ---- gabungkan seluruh video -----------------------------------------
    rows = df.loc[[i for i, _ in ok_rows]].reset_index(drop=True)
    n = len(ok_rows)
    X = np.zeros((n, TARGET, N_FEAT), dtype=np.float32)
    comp = np.zeros((n, TARGET, 4), dtype=np.uint8)
    vis = np.zeros((n, TARGET, N_POSE), dtype=np.float32)
    fmask = np.zeros((n, TARGET), dtype=np.uint8)
    res = np.zeros((n, 2), dtype=np.int32)
    n_raw_arr = np.zeros(n, dtype=np.int32)
    n_trim_arr = np.zeros(n, dtype=np.int32)
    t_start_arr = np.zeros(n, dtype=np.int32)
    t_end_arr = np.zeros(n, dtype=np.int32)
    tok_arr = np.zeros(n, dtype=np.uint8)

    for j, (i, cfile) in enumerate(ok_rows):
        d = np.load(cfile)
        X[j], comp[j], vis[j], fmask[j] = d["X"], d["comp"], d["vis"], d["fmask"]
        res[j] = (int(d["width"]), int(d["height"]))
        n_raw_arr[j] = int(d["n_raw"])
        n_trim_arr[j] = int(d["n_trim"])
        t_start_arr[j] = int(d["trim_start"])
        t_end_arr[j] = int(d["trim_end"])
        tok_arr[j] = int(d["trimmed_ok"])

    label_names = np.array(sorted(rows["label"].unique()))
    y = np.array([list(label_names).index(l) for l in rows["label"]], dtype=np.int64)

    np.savez_compressed(
        a.output_dir / "features_345.npz",
        X=X,
        frame_mask=fmask,
        component_mask=comp,
        pose_visibility=vis,
        y=y,
        label_names=label_names,
        fold=rows["fold"].to_numpy(),
        subject=rows["subject"].to_numpy(),
        n_frames=n_trim_arr,          # panjang efektif setelah trim awalan/akhiran!
        n_frames_raw=n_raw_arr,       # panjang mentah asli sebelum trim
        trim_start=t_start_arr,
        trim_end=t_end_arr,
        resolution=res,
        files=rows["final_filepath"].to_numpy().astype(str),
    )

    # Simpan laporan trim per video untuk transparansi BAB III/IV
    trim_df = pd.DataFrame({
        "file": rows["final_filepath"].astype(str),
        "label": rows["label"].astype(str),
        "subject": rows["subject"].astype(int),
        "fold": rows["fold"].astype(int),
        "n_frames_raw": n_raw_arr,
        "trim_start": t_start_arr,
        "trim_end": t_end_arr,
        "n_frames_trimmed": n_trim_arr,
        "cut_lead": t_start_arr,
        "cut_trail": n_raw_arr - 1 - t_end_arr,
        "trimmed_ok": tok_arr,
    })
    trim_df.to_csv(a.output_dir / "trim_report.csv", index=False)

    meta = {
        "mediapipe_version": mp_version,
        "api": "legacy",
        "size": a.size,
        "min_conf": a.min_conf,
        "trimmed": True,
        "trim_margin": a.margin,
        "trim_min_len": a.min_len,
        "selected_csv": str(a.selected_csv),
        "n_videos": n,
        "n_failed": len(failed),
        "layout_slices": SLICES,
        "component_order": COMPONENTS,
        "lips_indices": lips,
        "coords": "x,y,z mentah (belum dinormalisasi, awalan/akhiran diam sudah dipotong)",
    }
    (a.output_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Ringkasan deteksi & statistik pemotongan
    valid = fmask.astype(bool)
    any_h = (comp[..., 0] == 1) | (comp[..., 1] == 1)
    start_h = [any_h[j, 0] for j in range(n)]
    end_h = [any_h[j, int(fmask[j].sum()) - 1] for j in range(n)]
    n_short_after = int((n_trim_arr < 30).sum())

    print(f"\n=== RINGKASAN EKSTRAKSI + TRIM ({a.output_dir}) ===")
    print(f"Tensor X           : {X.shape} | berhasil: {n} | gagal: {len(failed)}")
    print(f"Panjang mentah     : mean={n_raw_arr.mean():.1f}, med={np.median(n_raw_arr):.1f}")
    print(f"Panjang pasca-trim : mean={n_trim_arr.mean():.1f}, med={np.median(n_trim_arr):.1f} | N<30: {n_short_after} ({n_short_after/n:.1%})")
    print(f"Rata-rata dipotong : awal={t_start_arr.mean():.1f} frame | akhir={(n_raw_arr - 1 - t_end_arr).mean():.1f} frame")
    print(f"Deteksi tangan     : awal(t=0)={np.mean(start_h):.1%} | akhir(t=L-1)={np.mean(end_h):.1%} | seluruh valid={any_h[valid].mean():.1%}")
    for c, name in enumerate(COMPONENTS):
        print(f"  {name:<11}: {comp[..., c][valid].mean():.1%}")
    print(f"Tersimpan: {a.output_dir / 'features_345.npz'} & trim_report.csv")


if __name__ == "__main__":
    main()
