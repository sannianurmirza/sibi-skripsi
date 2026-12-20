"""
Cara 1 - Tahap 1: Penentuan 30 Indeks & Pengambilan 30 Frame Berjarak Merata (Evenly Spaced Sampling)
Siap dijalankan di Lokal maupun Google Colab.
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

DEFAULT_MANIFEST = Path(r"c:\Users\PENS\Documents\nia\skripshy\data\data fix dipakai\manifest_kata.csv")


def get_evenly_spaced_indices(total_frames: int, target_frames: int = 30) -> np.ndarray:
    """Hitung tepat `target_frames` indeks berjarak merata dari 0 s.d. total_frames - 1."""
    if total_frames <= 0:
        raise ValueError(f"total_frames harus > 0, diterima: {total_frames}")
    return np.round(np.linspace(0, total_frames - 1, target_frames)).astype(int)


def sample_30_frames(video_path: str | Path, target_frames: int = 30) -> tuple[list[np.ndarray], np.ndarray, int]:
    """
    Baca seluruh frame video secara berurutan, lalu ambil `target_frames` frame
    berdasarkan indeks berjarak merata.

    Returns:
        sampled_frames: List berisi 30 frame (BGR uint8).
        indices: Array 30 indeks frame yang dipilih dari video asli.
        original_total: Jumlah frame asli yang berhasil dibaca.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Gagal membuka video: {video_path}")

    raw_frames: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        raw_frames.append(frame)
    cap.release()

    original_total = len(raw_frames)
    indices = get_evenly_spaced_indices(original_total, target_frames=target_frames)
    sampled_frames = [raw_frames[idx] for idx in indices]
    return sampled_frames, indices, original_total


def pick_demo_videos(manifest_path: Path) -> list[tuple[str, str]]:
    """Ambil 3 contoh video dari manifest: pendek (<15), pas (30), dan panjang (>50)."""
    with open(manifest_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    short_ex = next((r for r in rows if int(r["frame_count"]) == 10), None) or min(rows, key=lambda r: int(r["frame_count"]))
    exact_ex = next((r for r in rows if int(r["frame_count"]) == 30), rows[0])
    long_ex = next((r for r in rows if int(r["frame_count"]) >= 54), max(rows, key=lambda r: int(r["frame_count"])))

    return [
        ("Video Pendek (Upsampling)", short_ex["filepath"]),
        ("Video Pas 30 Frame", exact_ex["filepath"]),
        ("Video Panjang (Downsampling)", long_ex["filepath"]),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo Cara 1 Tahap 1: Sampling 30 Frame Merata.")
    parser.add_argument("--video", type=Path, default=None, help="Path ke 1 file video .mp4 untuk diuji.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Path ke manifest_kata.csv.")
    parser.add_argument("--target-frames", type=int, default=30, help="Jumlah frame target (default: 30).")
    args = parser.parse_args()

    if args.video is not None:
        samples = [("Video Uji", str(args.video))]
    else:
        samples = pick_demo_videos(args.manifest)

    for tag, vpath in samples:
        frames, indices, orig_len = sample_30_frames(vpath, target_frames=args.target_frames)
        arr_shape = np.stack(frames, axis=0).shape
        print(f"=== {tag} ===")
        print(f"File           : {Path(vpath).name}")
        print(f"Frame asli (N) : {orig_len} -> Hasil sampling: {arr_shape}")
        print(f"30 Indeks      : {indices.tolist()}\n")


if __name__ == "__main__":
    main()
