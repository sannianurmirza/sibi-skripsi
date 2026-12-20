"""
Evaluasi 11: Benchmark Efisiensi Model M11 (Jumlah Parameter, Ukuran Model, Latensi Fitur & Inferensi).

Mengukur:
  1. Jumlah parameter trainable per modul (hp_proj, lips_proj, lips_gate, BiLSTM, Temporal Attention, Classifier)
  2. Ukuran file bobot model (.pt) dalam MB
  3. Waktu transformasi fitur M11 (hand-local + velocity + rasio geometris bibir) per video di CPU
  4. Waktu inferensi jaringan per video (batch=1 real-time & batch=32 throughput) di CPU dan GPU (jika ada)
  5. Opsional (--with-mediapipe): latensi ekstraksi MediaPipe Holistic rata-rata per frame & per video 30 frame
     pada sampel video asli dari selected_videos.csv

Contoh:
  python scripts/benchmark_efficiency.py
  python scripts/benchmark_efficiency.py --with-mediapipe
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from preprocess_features import T, load_norm
from train_multimodal_attention import (
    DEFAULT_DATA,
    DEFAULT_META,
    DEFAULT_OUT,
    MultimodalBiLSTMAttn,
    extract_hands_pose,
    extract_lips,
)

BASE = Path(r"C:\Users\PENS\Documents\nia\skripshy")
SELECTED_CSV = BASE / "data" / "data fix dipakai" / "kata_final" / "selected_videos.csv"


def count_params(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def benchmark_inference(model: torch.nn.Module, device: torch.device, in_dim: int, batch_size: int, repeats: int = 200):
    model = model.to(device).eval()
    x = torch.randn(batch_size, T, in_dim, device=device)
    lengths = torch.full((batch_size,), T, dtype=torch.int64, device=device)

    with torch.no_grad():
        for _ in range(30):
            _ = model(x, lengths)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(repeats):
            _ = model(x, lengths)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

    ms_per_batch = (elapsed / repeats) * 1000.0
    ms_per_video = ms_per_batch / batch_size
    return round(ms_per_batch, 4), round(ms_per_video, 4)


def benchmark_mediapipe_sample(max_videos: int = 5) -> dict | None:
    if not SELECTED_CSV.exists():
        return None
    try:
        import cv2
        import mediapipe as mp
    except Exception:
        return None

    if not hasattr(mp, "solutions") or not hasattr(mp.solutions, "holistic"):
        return None

    df = pd.read_csv(SELECTED_CSV)
    col = "final_filepath" if "final_filepath" in df.columns else "filepath"
    paths = [Path(p) for p in df[col].tolist() if Path(p).exists()][:max_videos]
    if not paths:
        return None

    frame_times = []
    with mp.solutions.holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as holistic:
        for p in paths:
            cap = cv2.VideoCapture(str(p))
            frames = []
            while len(frames) < 30:
                ok, fr = cap.read()
                if not ok:
                    break
                frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            cap.release()
            for fr in frames:
                t0 = time.perf_counter()
                _ = holistic.process(fr)
                frame_times.append((time.perf_counter() - t0) * 1000.0)

    if not frame_times:
        return None
    ms_frame = float(np.mean(frame_times))
    return {
        "n_sample_videos": len(paths),
        "n_frames_measured": len(frame_times),
        "ms_per_frame_cpu": round(ms_frame, 2),
        "ms_per_30frames_cpu": round(ms_frame * 30.0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluasi 11: Efisiensi Parameter & Waktu Inferensi M11.")
    ap.add_argument("--run-name", default="A00_m11_reference")
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--meta", type=Path, default=DEFAULT_META)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--with-mediapipe", action="store_true", help="Ukur juga latensi MediaPipe Holistic pada sampel video.")
    args = ap.parse_args()

    out_dir = args.out_dir or (args.results_dir / "analysis")
    out_dir.mkdir(parents=True, exist_ok=True)

    d = load_norm(args.data)
    n_videos = int(d["X_norm"].shape[0])
    n_classes = int(len(d["label_names"]))

    # 1. Waktu rekayasa fitur M11
    t0 = time.perf_counter()
    X_hp, _ = extract_hands_pose(d, use_z=True, add_velocity=True, add_hand_local=True)
    X_l, _ = extract_lips(d, args.meta, lips_mode="geo", use_z=True)
    feat_ms_total = (time.perf_counter() - t0) * 1000.0
    feat_ms_per_video = feat_ms_total / n_videos

    hp_dim, lips_dim = X_hp.shape[-1], X_l.shape[-1]
    in_dim = hp_dim + lips_dim

    model = MultimodalBiLSTMAttn(
        hp_dim=hp_dim,
        lips_dim=lips_dim,
        n_classes=n_classes,
        fusion="gated",
        hidden=128,
        lips_hidden=32,
        layers=2,
        dropout=0.3,
        lips_dropout=0.5,
        attention=True,
    )

    param_breakdown = {
        "hp_proj": count_params(model.hp_proj),
        "lips_proj": count_params(model.lips_proj),
        "lips_gate": count_params(model.lips_gate),
        "bilstm": count_params(model.lstm),
        "temporal_attention": count_params(model.pool),
        "classifier_head": count_params(model.head),
        "total_trainable": count_params(model),
    }

    ckpt_path = args.results_dir / args.run_name / "models" / "fold0.pt"
    ckpt_mb = round(ckpt_path.stat().st_size / (1024 * 1024), 3) if ckpt_path.exists() else None

    # 2. Latensi CPU & GPU
    _, cpu_b1_ms = benchmark_inference(model, torch.device("cpu"), in_dim, batch_size=1, repeats=200)
    _, cpu_b32_ms = benchmark_inference(model, torch.device("cpu"), in_dim, batch_size=32, repeats=100)

    gpu_b1_ms, gpu_b32_ms, gpu_name = None, None, None
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        _, gpu_b1_ms = benchmark_inference(model, torch.device("cuda"), in_dim, batch_size=1, repeats=300)
        _, gpu_b32_ms = benchmark_inference(model, torch.device("cuda"), in_dim, batch_size=32, repeats=200)

    mp_bench = benchmark_mediapipe_sample() if args.with_mediapipe else None

    result = {
        "model": "M11 (Gated Multimodal BiLSTM + Masked Temporal Attention)",
        "input_shape_per_video": [T, in_dim],
        "hp_dim": hp_dim,
        "lips_dim": lips_dim,
        "parameters": param_breakdown,
        "checkpoint_size_mb": ckpt_mb,
        "feature_transform_ms_per_video_cpu": round(feat_ms_per_video, 4),
        "inference_cpu_ms_per_video_batch1": cpu_b1_ms,
        "inference_cpu_ms_per_video_batch32": cpu_b32_ms,
        "gpu_device": gpu_name,
        "inference_gpu_ms_per_video_batch1": gpu_b1_ms,
        "inference_gpu_ms_per_video_batch32": gpu_b32_ms,
        "mediapipe_holistic_cpu": mp_bench,
    }

    (out_dir / "efficiency_benchmark.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    rows = [
        {"Metrik": "Total Parameter Trainable", "Nilai": f"{param_breakdown['total_trainable']:,}"},
        {"Metrik": "  - Proyeksi Tangan+Pose (hp_proj)", "Nilai": f"{param_breakdown['hp_proj']:,}"},
        {"Metrik": "  - Proyeksi & Gate Bibir (lips_proj + gate)", "Nilai": f"{param_breakdown['lips_proj'] + param_breakdown['lips_gate']:,}"},
        {"Metrik": "  - 2-Layer BiLSTM", "Nilai": f"{param_breakdown['bilstm']:,}"},
        {"Metrik": "  - Temporal Attention", "Nilai": f"{param_breakdown['temporal_attention']:,}"},
        {"Metrik": "  - Classifier MLP Head", "Nilai": f"{param_breakdown['classifier_head']:,}"},
        {"Metrik": "Ukuran Checkpoint (.pt)", "Nilai": f"{ckpt_mb} MB" if ckpt_mb else "n/a"},
        {"Metrik": "Transformasi Fitur (CPU / video)", "Nilai": f"{feat_ms_per_video:.3f} ms"},
        {"Metrik": "Inferensi Model CPU (batch=1 / video)", "Nilai": f"{cpu_b1_ms:.3f} ms"},
        {"Metrik": "Inferensi Model CPU (batch=32 / video)", "Nilai": f"{cpu_b32_ms:.3f} ms"},
    ]
    if gpu_b1_ms is not None:
        rows.append({"Metrik": f"Inferensi Model GPU ({gpu_name}, batch=1)", "Nilai": f"{gpu_b1_ms:.3f} ms"})
        rows.append({"Metrik": f"Inferensi Model GPU ({gpu_name}, batch=32)", "Nilai": f"{gpu_b32_ms:.3f} ms"})
    if mp_bench is not None:
        rows.append({"Metrik": "Ekstraksi MediaPipe Holistic CPU (per frame)", "Nilai": f"{mp_bench['ms_per_frame_cpu']:.2f} ms"})
        rows.append({"Metrik": "Ekstraksi MediaPipe Holistic CPU (30 frame)", "Nilai": f"{mp_bench['ms_per_30frames_cpu']:.2f} ms"})

    df_out = pd.DataFrame(rows)
    df_out.to_csv(out_dir / "efficiency_summary.csv", index=False)
    print("=== Evaluasi 11: Ringkasan Efisiensi M11 ===")
    print(df_out.to_string(index=False))
    print(f"\nTersimpan di: {out_dir / 'efficiency_summary.csv'}")


if __name__ == "__main__":
    main()
