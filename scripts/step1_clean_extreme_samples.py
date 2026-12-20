"""
Step 1: Pembersihan Sampel Ekstrem & Audit Statistik Rinci Per Kata (Siap untuk Lokal & Google Colab)

Cara pakai di Google Colab:
1. Mount Google Drive:
   from google.colab import drive
   drive.mount('/content/drive')
2. Jalankan skrip (cek dulu dengan --dry-run sebelum menghapus):
   !python step1_clean_extreme_samples.py --dataset-dir "/content/drive/MyDrive/path/ke/kata" --dry-run
3. Eksekusi penghapusan permanen:
   !python step1_clean_extreme_samples.py --dataset-dir "/content/drive/MyDrive/path/ke/kata"
"""

import argparse
import csv
import re
import shutil
import statistics
from collections import defaultdict
from pathlib import Path

import cv2

DEFAULT_DATASET_DIR = Path(r"c:\Users\PENS\Documents\nia\skripshy\data\data fix dipakai\kata")
DEFAULT_OUTPUT_DIR = Path(r"c:\Users\PENS\Documents\nia\skripshy\data\data fix dipakai")


def parse_filename_metadata(filename: str) -> tuple[int | None, int | None, int | None]:
    """Ekstrak subject_id, sentence_id, dan rep_id dari nama file video."""
    subj = re.search(r"subject-(\d+)", filename)
    sent = re.search(r"sentence-(\d+)", filename)
    rep = re.search(r"rep-(\d+)", filename)
    return (
        int(subj.group(1)) if subj else None,
        int(sent.group(1)) if sent else None,
        int(rep.group(1)) if rep else None,
    )


def inspect_video(video_path: Path) -> tuple[int, float, int, int, float, bool]:
    """Baca metadata video menggunakan OpenCV."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0, 0.0, 0, 0, 0.0, False

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    is_valid = frame_count > 0 and width > 0 and height > 0 and fps > 0
    duration_sec = round(frame_count / fps, 4) if fps > 0 else 0.0
    return frame_count, round(fps, 2), width, height, duration_sec, is_valid


def check_extreme_reason(
    is_valid: bool,
    frame_count: int,
    min_frames: int,
    max_frames: int | None,
) -> str | None:
    """Tentukan apakah video tergolong sampel ekstrem/rusak beserta alasannya."""
    if not is_valid:
        return "video_korup_atau_tidak_terbaca (frame_count/resolusi/fps tidak valid)"
    if frame_count < min_frames:
        return f"durasi_terlalu_pendek ({frame_count} frame < batas minimum {min_frames} frame)"
    if max_frames is not None and frame_count > max_frames:
        return f"durasi_terlalu_panjang ({frame_count} frame > batas maksimum {max_frames} frame)"
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Bersihkan sampel video ekstrem dan buat statistik rinci per kata.")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR, help="Path folder dataset kata.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Folder simpan file CSV laporan.")
    parser.add_argument("--min-frames", type=int, default=10, help="Batas minimum jumlah frame (default: 10).")
    parser.add_argument(
        "--max-frames",
        type=int,
        default=90,
        help="Batas maksimum jumlah frame; isi 0 untuk menonaktifkan (default: 90).",
    )
    parser.add_argument(
        "--backup-dir",
        type=Path,
        default=None,
        help="Opsional: pindahkan file yang dihapus ke folder backup alih-alih menghapus permanen.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Simulasi saja tanpa menghapus/memindahkan file.")
    args = parser.parse_args()

    dataset_dir: Path = args.dataset_dir
    output_dir: Path = args.output_dir
    min_frames: int = args.min_frames
    max_frames: int | None = None if args.max_frames <= 0 else args.max_frames

    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Folder dataset tidak ditemukan: {dataset_dir}")

    class_dirs = sorted([p for p in dataset_dir.iterdir() if p.is_dir()], key=lambda p: p.name)
    kept_rows: list[dict] = []
    removed_rows: list[dict] = []
    per_word_frames: dict[str, list[int]] = defaultdict(list)
    per_word_durs: dict[str, list[float]] = defaultdict(list)
    per_word_subjects: dict[str, set[int]] = defaultdict(set)

    for class_id, class_dir in enumerate(class_dirs):
        label = class_dir.name
        video_files = sorted([p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() == ".mp4"])
        for video_path in video_files:
            subject_id, sentence_id, rep_id = parse_filename_metadata(video_path.name)
            fc, fps, w, h, dur, is_valid = inspect_video(video_path)
            reason = check_extreme_reason(is_valid, fc, min_frames, max_frames)

            record = {
                "filepath": str(video_path),
                "relative_path": str(video_path.relative_to(dataset_dir)),
                "label": label,
                "class_id": class_id,
                "filename": video_path.name,
                "subject_id": subject_id if subject_id is not None else "",
                "sentence_id": sentence_id if sentence_id is not None else "",
                "rep_id": rep_id if rep_id is not None else "",
                "frame_count": fc,
                "fps": fps,
                "width": w,
                "height": h,
                "duration_sec": dur,
                "is_valid": is_valid,
            }

            if reason is not None:
                removed_rows.append({**record, "alasan_hapus": reason})
                if not args.dry_run:
                    if args.backup_dir is not None:
                        target_backup = args.backup_dir / label / video_path.name
                        target_backup.parent.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(video_path), str(target_backup))
                    else:
                        video_path.unlink()
            else:
                kept_rows.append(record)
                per_word_frames[label].append(fc)
                per_word_durs[label].append(dur)
                if subject_id is not None:
                    per_word_subjects[label].add(subject_id)

        # Hapus folder kelas jika menjadi kosong setelah pembersihan
        if not args.dry_run and not any(class_dir.iterdir()):
            class_dir.rmdir()

    # Re-index class_id secara berurutan (0..K-1) hanya untuk kelas yang tersisa
    remaining_labels = sorted(per_word_frames.keys())
    label_to_id = {lbl: idx for idx, lbl in enumerate(remaining_labels)}
    for row in kept_rows:
        row["class_id"] = label_to_id[row["label"]]

    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Simpan manifest bersih
    manifest_path = output_dir / "manifest_kata.csv"
    if kept_rows:
        with open(manifest_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(kept_rows[0].keys()))
            writer.writeheader()
            writer.writerows(kept_rows)

    # 2. Simpan daftar sampel yang dihapus + alasannya
    removed_path = output_dir / "removed_samples.csv"
    removed_fields = (
        list(removed_rows[0].keys())
        if removed_rows
        else [
            "filepath", "relative_path", "label", "class_id", "filename",
            "subject_id", "sentence_id", "rep_id", "frame_count", "fps",
            "width", "height", "duration_sec", "is_valid", "alasan_hapus",
        ]
    )
    with open(removed_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=removed_fields)
        writer.writeheader()
        writer.writerows(removed_rows)

    # 3. Hitung & simpan statistik rinci per kata
    total_kept = len(kept_rows)
    summary_rows: list[dict] = []
    all_fc: list[int] = []
    for class_dir in class_dirs:
        label = class_dir.name
        fcs = per_word_frames[label]
        durs = per_word_durs[label]
        all_fc.extend(fcs)
        if not fcs:
            continue
        summary_rows.append({
            "label": label,
            "jumlah_video": len(fcs),
            "persentase_%": round((len(fcs) / total_kept) * 100, 2) if total_kept else 0.0,
            "jumlah_subjek": len(per_word_subjects[label]),
            "min_frame": min(fcs),
            "max_frame": max(fcs),
            "mean_frame": round(statistics.mean(fcs), 2),
            "median_frame": round(statistics.median(fcs), 2),
            "std_frame": round(statistics.stdev(fcs), 2) if len(fcs) > 1 else 0.0,
            "mean_durasi_detik": round(statistics.mean(durs), 2),
        })

    summary_path = output_dir / "ringkasan_per_kata.csv"
    if summary_rows:
        with open(summary_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)

    # Cetak laporan ringkas
    mode_str = "DRY-RUN (simulasi)" if args.dry_run else ("BACKUP-MOVE" if args.backup_dir else "HAPUS PERMANEN")
    print(f"=== HASIL PEMBERSIHAN SAMPEL EKSTREM [{mode_str}] ===")
    print(f"Ambang batas: min_frames={min_frames}, max_frames={max_frames}")
    print(f"Total video awal  : {total_kept + len(removed_rows)}")
    print(f"Total dihapus     : {len(removed_rows)}")
    print(f"Total tersisa     : {total_kept} ({len(summary_rows)} kelas kata)")
    if all_fc:
        print(
            f"Statistik frame bersih -> Min: {min(all_fc)}, Max: {max(all_fc)}, "
            f"Mean: {statistics.mean(all_fc):.2f}, Median: {statistics.median(all_fc):.2f}, "
            f"Std: {statistics.stdev(all_fc):.2f}"
        )

    print("\nDaftar sampel yang dihapus:")
    if not removed_rows:
        print("  (Tidak ada sampel ekstrem yang memenuhi kriteria penghapusan)")
    for r in removed_rows:
        print(f"  - {r['relative_path']} | {r['frame_count']} frame ({r['duration_sec']}s) | Alasan: {r['alasan_hapus']}")

    print("\n--- Data Rinci Setiap Kata ---")
    print(f"{'Kata':10s} | {'Jml':>4s} | {'%':>5s} | {'Subj':>4s} | {'Min':>3s} | {'Max':>3s} | {'Mean':>6s} | {'Med':>5s} | {'Std':>5s} | {'Dur(s)':>6s}")
    for s in summary_rows:
        print(
            f"{s['label']:10s} | {s['jumlah_video']:4d} | {s['persentase_%']:5.2f} | {s['jumlah_subjek']:4d} | "
            f"{s['min_frame']:3d} | {s['max_frame']:3d} | {s['mean_frame']:6.2f} | {s['median_frame']:5.1f} | "
            f"{s['std_frame']:5.2f} | {s['mean_durasi_detik']:6.2f}"
        )

    print(f"\nFile laporan disimpan:\n  1. {manifest_path}\n  2. {removed_path}\n  3. {summary_path}")


if __name__ == "__main__":
    main()
