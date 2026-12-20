"""Step 1: Audit dataset video SIBI (kata) dan buat file indeks manifest_kata.csv."""

import csv
import os
import re
import statistics
from collections import Counter
from pathlib import Path

import cv2

DATASET_DIR = Path(r"c:\Users\PENS\Documents\nia\skripshy\data\data fix dipakai\kata")
OUTPUT_CSV = Path(r"c:\Users\PENS\Documents\nia\skripshy\data\data fix dipakai\manifest_kata.csv")
SHORT_FRAME_THRESHOLD = 15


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
    """Baca metadata video (frame_count, fps, width, height, duration_sec, is_valid)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0, 0.0, 0, 0, 0.0, False

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    is_valid = frame_count > 0 and width > 0 and height > 0
    duration_sec = round(frame_count / fps, 4) if fps > 0 else 0.0
    return frame_count, round(fps, 2), width, height, duration_sec, is_valid


def main() -> None:
    if not DATASET_DIR.is_dir():
        raise FileNotFoundError(f"Folder dataset tidak ditemukan: {DATASET_DIR}")

    class_dirs = sorted([p for p in DATASET_DIR.iterdir() if p.is_dir()], key=lambda p: p.name)
    rows: list[dict] = []
    class_counts: Counter[str] = Counter()
    frame_counts: list[int] = []
    invalid_videos: list[str] = []
    short_videos: list[dict] = []

    for class_id, class_dir in enumerate(class_dirs):
        label = class_dir.name
        video_files = sorted([p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() == ".mp4"])
        for video_path in video_files:
            subject_id, sentence_id, rep_id = parse_filename_metadata(video_path.name)
            fc, fps, w, h, dur, is_valid = inspect_video(video_path)

            row = {
                "filepath": str(video_path),
                "relative_path": str(video_path.relative_to(DATASET_DIR)),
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
            rows.append(row)
            class_counts[label] += 1

            if is_valid:
                frame_counts.append(fc)
                if fc < SHORT_FRAME_THRESHOLD:
                    short_videos.append(row)
            else:
                invalid_videos.append(str(video_path))

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Manifest disimpan ke: {OUTPUT_CSV}")
    print(f"Total kelas: {len(class_dirs)} | Total video: {len(rows)} | Invalid: {len(invalid_videos)}")
    if frame_counts:
        print(
            f"Statistik frame -> Min: {min(frame_counts)}, Max: {max(frame_counts)}, "
            f"Mean: {statistics.mean(frame_counts):.2f}, Median: {statistics.median(frame_counts):.2f}, "
            f"Std: {statistics.stdev(frame_counts):.2f}"
        )

    short_videos.sort(key=lambda r: (r["frame_count"], r["label"], r["filename"]))
    print(f"\nVideo dengan frame_count < {SHORT_FRAME_THRESHOLD} ({len(short_videos)} file):")
    for item in short_videos:
        print(f"  - [{item['frame_count']:2d} frame | {item['duration_sec']:.2f}s] {item['filepath']}")


if __name__ == "__main__":
    main()
