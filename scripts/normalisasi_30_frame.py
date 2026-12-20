"""
Normalisasi jumlah frame video -> 30 timestep (tanpa ekstraksi fitur).

Aturan:
  N > 30  : uniform downsampling (np.round(np.linspace(0, N-1, 30)))
  N == 30 : dibiarkan (0..29)
  N < 30  : --short-mode pad       -> zero post-padding (default; indeks -1 = padding)
            --short-mode duplicate -> evenly spaced upsampling (baseline Ho & Santoso)

Output (di --output-dir):
  frame_index.csv : filepath, relative_path, label, subject, n_frames,
                    n_valid, indices (JSON), frame_mask (JSON)
  frames/*.npy    : opsional (--save-frames), SANGAT BESAR, biasanya tidak perlu

Contoh:
  python frame_normalization.py --label-level 1
  python frame_normalization.py --label-level 1 --subject-level 2
  python frame_normalization.py --short-mode duplicate --output-dir out_baseline

Struktur folder yang diasumsikan (dihitung dari --input-dir):
  kata/<kelas>/<...>/video.mp4   -> label = folder tingkat --label-level
  --subject-level (opsional)     -> folder tingkat tsb dipakai sbg ID signer
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

DEFAULT_DIR = Path(r"C:\Users\PENS\Documents\nia\skripshy\data\data fix dipakai\kata")
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}
TARGET = 30


def normalize_indices(n: int, target: int = TARGET, short_mode: str = "pad"):
    """Return (indices, frame_mask). Indeks -1 = posisi padding (hanya mode 'pad')."""
    if n <= 0:
        raise ValueError("Jumlah frame harus > 0")
    if n >= target and n == target:
        idx = np.arange(target)
        mask = np.ones(target, dtype=bool)
    elif n > target:
        idx = np.round(np.linspace(0, n - 1, target)).astype(int)
        mask = np.ones(target, dtype=bool)
    elif short_mode == "duplicate":
        idx = np.round(np.linspace(0, n - 1, target)).astype(int)
        mask = np.ones(target, dtype=bool)
    else:  # pad
        idx = np.full(target, -1, dtype=int)
        idx[:n] = np.arange(n)
        mask = idx >= 0
    return idx, mask


def count_frames(path: Path) -> int:
    """Hitung frame yang benar-benar terbaca (lebih andal dari CAP_PROP_FRAME_COUNT)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Gagal membuka video: {path}")
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    return n


def load_normalized_frames(path: Path, indices: np.ndarray, size: int | None = 224):
    """Return (30, H, W, 3) uint8 BGR. Posisi padding (-1) = 0. Ingat: MediaPipe butuh RGB."""
    needed = set(indices[indices >= 0].tolist())
    kept = {}
    cap = cv2.VideoCapture(str(path))
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i in needed:
            kept[i] = cv2.resize(frame, (size, size)) if size else frame
        i += 1
    cap.release()

    if not kept:
        raise RuntimeError(f"Tidak ada frame terbaca: {path}")

    sample = next(iter(kept.values()))
    out = np.zeros((len(indices),) + sample.shape, dtype=np.uint8)
    for t, idx in enumerate(indices):
        if idx >= 0:
            out[t] = kept[int(idx)]
    return out


def load_manifest_counts(manifest: Path, path_col: str, count_col: str) -> dict[str, int]:
    """Peta nama file -> frame_count dari manifest (untuk cek silang)."""
    with open(manifest, encoding="utf-8") as f:
        return {Path(r[path_col]).name: int(r[count_col]) for r in csv.DictReader(f)}


def main() -> None:
    p = argparse.ArgumentParser(description="Normalisasi frame -> 30 (indeks + frame_mask).")
    p.add_argument("--input-dir", type=Path, default=DEFAULT_DIR)
    p.add_argument("--output-dir", type=Path, default=Path("output_frame_norm"))
    p.add_argument("--label-level", type=int, default=1,
                   help="Tingkat folder untuk label (1 = subfolder pertama di bawah input-dir).")
    p.add_argument("--subject-level", type=int, default=None,
                   help="Tingkat folder untuk ID signer (opsional, untuk split per signer).")
    p.add_argument("--short-mode", choices=["pad", "duplicate"], default="pad",
                   help="Perlakuan N < 30: pad (zero post-padding) atau duplicate (merata).")
    p.add_argument("--manifest", type=Path, default=None, help="Opsional: manifest CSV untuk cek silang jumlah frame.")
    p.add_argument("--manifest-path-col", default="filepath")
    p.add_argument("--manifest-count-col", default="frame_count")
    p.add_argument("--save-frames", action="store_true",
                   help="Simpan frame (30,H,W,3) per video sebagai .npy (SANGAT BESAR).")
    p.add_argument("--size", type=int, default=224, help="Resize persegi jika --save-frames.")
    a = p.parse_args()

    if not a.input_dir.exists():
        raise SystemExit(f"Folder tidak ditemukan: {a.input_dir}")

    videos = sorted(f for f in a.input_dir.rglob("*") if f.suffix.lower() in VIDEO_EXT)
    if not videos:
        raise SystemExit(f"Tidak ada video di {a.input_dir}")

    a.output_dir.mkdir(parents=True, exist_ok=True)
    if a.save_frames:
        (a.output_dir / "frames").mkdir(exist_ok=True)

    manifest_counts = None
    if a.manifest:
        manifest_counts = load_manifest_counts(a.manifest, a.manifest_path_col, a.manifest_count_col)

    rows, failed, mismatches = [], [], []
    for k, v in enumerate(videos, 1):
        try:
            rel = v.relative_to(a.input_dir)
            folders = rel.parts[:-1]
            if len(folders) < a.label_level:
                raise ValueError(f"Struktur folder kurang dalam untuk --label-level={a.label_level}: {rel}")
            label = folders[a.label_level - 1]

            subject = ""
            if a.subject_level is not None:
                if len(folders) < a.subject_level:
                    raise ValueError(f"Struktur folder kurang dalam untuk --subject-level={a.subject_level}: {rel}")
                subject = folders[a.subject_level - 1]

            n = count_frames(v)
            if n == 0:
                raise RuntimeError("Video kosong / tidak terbaca")

            if manifest_counts is not None and v.name in manifest_counts and manifest_counts[v.name] != n:
                mismatches.append((str(rel), manifest_counts[v.name], n))

            idx, mask = normalize_indices(n, TARGET, a.short_mode)
            rows.append({
                "filepath": str(v),
                "relative_path": str(rel),
                "label": label,
                "subject": subject,
                "n_frames": n,
                "n_valid": int(mask.sum()),
                "indices": json.dumps(idx.tolist()),
                "frame_mask": json.dumps(mask.astype(int).tolist()),
            })

            if a.save_frames:
                uid = "__".join(rel.with_suffix("").parts)
                arr = load_normalized_frames(v, idx, a.size)
                np.save(a.output_dir / "frames" / f"{uid}.npy", arr)
        except Exception as e:
            failed.append((str(v), str(e)))

        if k % 100 == 0 or k == len(videos):
            print(f"{k}/{len(videos)} video diproses")

    if not rows:
        for path, err in failed[:10]:
            print("GAGAL:", path, "->", err)
        raise SystemExit("Semua video gagal diproses.")

    with open(a.output_dir / "frame_index.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    ns = np.array([r["n_frames"] for r in rows])
    print(f"\nMode N<30   : {a.short_mode}")
    print(f"Berhasil    : {len(rows)} | Gagal: {len(failed)}")
    print(f"N min/median/maks: {ns.min()}/{int(np.median(ns))}/{ns.max()}")
    print(f"N < 30: {(ns < 30).sum()} ({(ns < 30).mean():.1%}) | "
          f"N = 30: {(ns == 30).sum()} | N > 30: {(ns > 30).sum()}")

    cnt = Counter(r["label"] for r in rows)
    print(f"\nJumlah kelas (label): {len(cnt)}")
    print("Contoh 10 kelas terbanyak:", cnt.most_common(10))
    if a.subject_level is not None:
        print(f"Jumlah signer (subject): {len(set(r['subject'] for r in rows))}")

    if mismatches:
        print(f"\nPERINGATAN: {len(mismatches)} video jumlah frame berbeda dari manifest (manifest vs terbaca):")
        for rel, m, c in mismatches[:10]:
            print(f"  {rel}: {m} vs {c}")

    for path, err in failed[:10]:
        print("GAGAL:", path, "->", err)

    print(f"\nTersimpan: {a.output_dir / 'frame_index.csv'}")


if __name__ == "__main__":
    main()