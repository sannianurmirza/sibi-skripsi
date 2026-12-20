"""
Ekstraksi fitur MediaPipe Holistic -> tensor (N, 30, 345) + mask.

Input : selected_videos.csv (kolom: final_filepath, label, subject, fold, n_frames, indices, ...)
Output: <output-dir>/cache/<label>__<nama>.npz   (per video, untuk resume)
        <output-dir>/features_345.npz             (gabungan, urutan sama dengan CSV)
        <output-dir>/meta.json, failed_videos.csv

Layout 345 fitur per timestep (x, y, z), nilai MENTAH (belum dinormalisasi):
  [  0: 63]  tangan kiri  (21 titik)
  [ 63:126]  tangan kanan (21 titik)
  [126:225]  pose         (33 titik)
  [225:345]  bibir        (40 titik, FACE_LANDMARKS_LIPS)
Sehingga varian ablation (tangan saja, +pose, +bibir) cukup di-slice dari array ini.

Array di features_345.npz:
  X                (N,30,345) float32   fitur; padding & komponen tak terdeteksi = 0
  frame_mask       (N,30)     uint8     1 = frame asli, 0 = padding
  component_mask   (N,30,4)   uint8     deteksi [tangan_kiri, tangan_kanan, pose, bibir]
  pose_visibility  (N,30,33)  float32
  y, label_names, fold, subject, n_frames, files

Alur per video:
  - baca frame BERURUTAN 0..max_idx (tracking MediaPipe tidak terputus)
  - jalankan Holistic pada SEMUA frame itu, simpan hanya hasil pada indeks terpilih
  - posisi padding (indeks -1) tidak diproses, tetap 0

Contoh:
  python extract_features.py --model holistic_landmarker.task          # MediaPipe baru (Tasks API)
  python extract_features.py --api legacy                              # MediaPipe lama (mp.solutions)
  python extract_features.py --api dummy --limit 20                    # uji alur tanpa MediaPipe
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path, PureWindowsPath

import cv2
import numpy as np
import pandas as pd

BASE = Path(r"C:\Users\PENS\Documents\nia\skripshy")
DEFAULT_CSV = BASE / "data" / "data fix dipakai" / "kata_final" / "selected_videos.csv"
DEFAULT_OUT = BASE / "features"

TARGET = 30
N_HAND, N_POSE = 21, 33
N_FEAT = (N_HAND * 2 + N_POSE + 40) * 3  # 345
SLICES = {"left_hand": (0, 63), "right_hand": (63, 126), "pose": (126, 225), "lips": (225, 345)}
COMPONENTS = ["left_hand", "right_hand", "pose", "lips"]
FPS_TS = 30  # dipakai hanya untuk timestamp monoton (VIDEO mode)

LIPS_FALLBACK = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 324, 318, 402, 317, 14, 87, 178, 88,
                 95, 185, 40, 39, 37, 0, 267, 269, 270, 409, 415, 310, 311, 312, 13, 82, 81, 80, 191, 78]


def get_lips_indices() -> list[int]:
    """40 indeks bibir (FACE_LANDMARKS_LIPS), terurut."""
    idx = None
    try:  # MediaPipe baru
        from mediapipe.tasks.python.vision import face_landmarker as fl
        conns = fl.FaceLandmarksConnections.FACE_LANDMARKS_LIPS
        idx = sorted({c.start for c in conns} | {c.end for c in conns})
    except Exception:
        try:  # MediaPipe lama
            import mediapipe as mp
            idx = sorted({a for c in mp.solutions.face_mesh.FACEMESH_LIPS for a in c})
        except Exception:
            idx = None
    if idx is None:
        idx = sorted(LIPS_FALLBACK)
    if len(idx) != 40:
        raise RuntimeError(f"Jumlah titik bibir {len(idx)} != 40")
    return idx


# ----------------------------------------------------------------------------
# Detektor
# ----------------------------------------------------------------------------
def _pts(lms):
    """Normalisasi berbagai bentuk keluaran landmark menjadi list titik (atau None)."""
    if lms is None:
        return None
    if hasattr(lms, "landmark"):
        lms = list(lms.landmark)
    else:
        lms = list(lms)
        if lms and isinstance(lms[0], (list, tuple)):
            lms = list(lms[0])
    return lms or None


def _xyz(points) -> np.ndarray:
    return np.array([[p.x, p.y, p.z] for p in points], dtype=np.float32)


def pack(left, right, pose, face, lips: list[int]) -> dict:
    out = {"left": None, "right": None, "pose": None, "pose_vis": None, "lips": None}
    p = _pts(left)
    if p is not None and len(p) == N_HAND:
        out["left"] = _xyz(p)
    p = _pts(right)
    if p is not None and len(p) == N_HAND:
        out["right"] = _xyz(p)
    p = _pts(pose)
    if p is not None and len(p) == N_POSE:
        out["pose"] = _xyz(p)
        out["pose_vis"] = np.array([getattr(q, "visibility", 0.0) or 0.0 for q in p], dtype=np.float32)
    p = _pts(face)
    if p is not None and len(p) > max(lips):
        out["lips"] = _xyz([p[i] for i in lips])
    return out


def conf_kwargs(options_cls, conf: float) -> dict:
    """Atur ambang kepercayaan sesuai nama opsi yang ada di versi MediaPipe terpasang
    (nama berbeda antar versi: *_landmarks_confidence vs *_presence_confidence)."""
    prefixes = ("min_face_detection", "min_face_landmarks", "min_face_presence",
                "min_pose_detection", "min_pose_landmarks", "min_pose_presence", "min_hand_landmarks")
    return {n: conf for n in options_cls.__dataclass_fields__
            if n.startswith(prefixes) and n.endswith("confidence")}


class TasksDetector:
    """MediaPipe baru: HolisticLandmarker (butuh file model .task)."""

    def __init__(self, model: Path, lips: list[int], conf: float):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        if not Path(model).exists():
            raise FileNotFoundError(f"File model tidak ditemukan: {model} (unduh holistic_landmarker.task)")
        self.mp, self.lips = mp, lips
        opts = vision.HolisticLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO,
            **conf_kwargs(vision.HolisticLandmarkerOptions, conf),
        )
        self.lm = vision.HolisticLandmarker.create_from_options(opts)

    def detect(self, rgb: np.ndarray, ts_ms: int) -> dict:
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        r = self.lm.detect_for_video(img, ts_ms)
        return pack(r.left_hand_landmarks, r.right_hand_landmarks, r.pose_landmarks, r.face_landmarks, self.lips)

    def close(self):
        self.lm.close()


class LegacyDetector:
    """MediaPipe lama: mp.solutions.holistic."""

    def __init__(self, lips: list[int], conf: float, complexity: int = 1):
        import mediapipe as mp
        if not hasattr(mp, "solutions"):
            raise RuntimeError("mp.solutions tidak ada di versi ini; pakai --api tasks")
        self.lips = lips
        self.h = mp.solutions.holistic.Holistic(
            static_image_mode=False, model_complexity=complexity, smooth_landmarks=True,
            min_detection_confidence=conf, min_tracking_confidence=conf)

    def detect(self, rgb: np.ndarray, ts_ms: int) -> dict:
        rgb = np.ascontiguousarray(rgb)
        rgb.flags.writeable = False
        r = self.h.process(rgb)
        return pack(r.left_hand_landmarks, r.right_hand_landmarks, r.pose_landmarks, r.face_landmarks, self.lips)

    def close(self):
        self.h.close()


class DummyDetector:
    """Hanya untuk menguji alur tanpa MediaPipe (data acak, ~15% komponen hilang)."""

    def __init__(self, lips: list[int], seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def detect(self, rgb, ts_ms) -> dict:
        r, miss = self.rng, lambda: self.rng.random() < 0.15
        return {
            "left": None if miss() else r.random((N_HAND, 3), dtype=np.float32),
            "right": None if miss() else r.random((N_HAND, 3), dtype=np.float32),
            "pose": None if miss() else r.random((N_POSE, 3), dtype=np.float32),
            "pose_vis": r.random(N_POSE, dtype=np.float32),
            "lips": None if miss() else r.random((40, 3), dtype=np.float32),
        }

    def close(self):
        pass


def make_detector_factory(args, lips: list[int]):
    api = args.api
    if api == "auto":
        import mediapipe as mp
        api = "legacy" if hasattr(mp, "solutions") and hasattr(mp.solutions, "holistic") else "tasks"
    if api == "tasks":
        return api, lambda: TasksDetector(args.model, lips, args.min_conf)
    if api == "legacy":
        return api, lambda: LegacyDetector(lips, args.min_conf)
    if api == "dummy":
        return api, lambda: DummyDetector(lips)
    raise ValueError(api)


# ----------------------------------------------------------------------------
# Pemrosesan video
# ----------------------------------------------------------------------------
def process_video(path: Path, indices: list[int], det_factory, size: int | None):
    """Return (X (30,345), comp_mask (30,4), pose_vis (30,33), width, height)."""
    if len(indices) != TARGET:
        raise ValueError(f"indices harus {TARGET} elemen, dapat {len(indices)}")
    needed = {i for i in indices if i >= 0}
    if not needed:
        raise ValueError("Tidak ada frame valid (semua indeks -1)")
    max_idx = max(needed)

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Gagal membuka video: {path}")
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if size and width != height:
        cap.release()
        raise RuntimeError(f"--size hanya untuk video persegi, ini {width}x{height}")

    det = det_factory()
    results: dict[int, dict] = {}
    try:
        for i in range(max_idx + 1):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Frame {i} tidak terbaca (butuh sampai {max_idx})")
            if size:
                frame = cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            r = det.detect(rgb, int(i * 1000 / FPS_TS))
            if i in needed:
                results[i] = r
    finally:
        cap.release()
        det.close()

    X = np.zeros((TARGET, N_FEAT), dtype=np.float32)
    comp = np.zeros((TARGET, 4), dtype=np.uint8)
    vis = np.zeros((TARGET, N_POSE), dtype=np.float32)
    for t, idx in enumerate(indices):
        if idx < 0:
            continue
        r = results[idx]
        for c, (key, name) in enumerate(zip(["left", "right", "pose", "lips"], COMPONENTS)):
            if r[key] is not None:
                a, b = SLICES[name]
                X[t, a:b] = r[key].reshape(-1)
                comp[t, c] = 1
        if r["pose_vis"] is not None:
            vis[t] = r["pose_vis"]

    if len(results) != len(needed):
        raise RuntimeError(f"Hasil {len(results)} != frame dibutuhkan {len(needed)}")
    return X, comp, vis, width, height


def resolve_path(row, video_root: Path | None) -> Path:
    p = Path(str(row["final_filepath"]))
    if p.exists():
        return p
    if video_root is not None:
        # basename lintas-OS (path di CSV berformat Windows, bisa dibaca di Colab/Linux)
        alt = video_root / str(row["label"]) / PureWindowsPath(str(row["final_filepath"])).name
        if alt.exists():
            return alt
    raise FileNotFoundError(f"Video tidak ditemukan: {p}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Ekstraksi MediaPipe Holistic -> (N,30,345).")
    ap.add_argument("--selected-csv", type=Path, default=DEFAULT_CSV)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--video-root", type=Path, default=None,
                    help="Folder kata_final (untuk Colab / jika path di CSV tidak ada di mesin ini).")
    ap.add_argument("--api", choices=["auto", "tasks", "legacy", "dummy"], default="auto")
    ap.add_argument("--model", type=Path, default=Path("holistic_landmarker.task"),
                    help="File model .task (hanya untuk --api tasks).")
    ap.add_argument("--min-conf", type=float, default=0.5)
    ap.add_argument("--size", type=int, default=None,
                    help="Resize persegi sebelum MediaPipe. Default None = resolusi asli.")
    ap.add_argument("--limit", type=int, default=None, help="Proses N video pertama saja (uji coba).")
    ap.add_argument("--overwrite", action="store_true", help="Abaikan cache, proses ulang.")
    a = ap.parse_args()

    df = pd.read_csv(a.selected_csv)
    need_cols = {"final_filepath", "label", "subject", "fold", "n_frames", "indices"}
    if not need_cols.issubset(df.columns):
        raise SystemExit(f"Kolom kurang di CSV: {sorted(need_cols - set(df.columns))} "
                         f"(pakai selected_videos.csv, bukan frame_index.csv)")
    if a.limit:
        df = df.head(a.limit).reset_index(drop=True)

    lips = get_lips_indices()
    api, factory = make_detector_factory(a, lips)
    try:
        import mediapipe as mp
        mp_version = mp.__version__
    except Exception:
        mp_version = "n/a"
    print(f"MediaPipe {mp_version} | api={api} | size={a.size or 'asli'} | video={len(df)}")

    cache = a.output_dir / "cache"
    cache.mkdir(parents=True, exist_ok=True)

    ok_rows, failed = [], []
    t0 = time.time()
    for k, (i, row) in enumerate(df.iterrows(), 1):
        uid = f"{row['label']}__{PureWindowsPath(str(row['final_filepath'])).stem}"
        cfile = cache / f"{uid}.npz"
        try:
            if cfile.exists() and not a.overwrite:
                ok_rows.append((i, cfile))
            else:
                path = resolve_path(row, a.video_root)
                idx = json.loads(row["indices"])
                X, comp, vis, w, h = process_video(path, idx, factory, a.size)
                np.savez_compressed(cfile, X=X, comp=comp, vis=vis, width=w, height=h)
                ok_rows.append((i, cfile))
        except Exception as e:
            failed.append({"filepath": row["final_filepath"], "error": str(e)})
        if k % 25 == 0 or k == len(df):
            el = time.time() - t0
            print(f"{k}/{len(df)} | {el / k:.1f} dtk/video | gagal: {len(failed)}")

    if failed:
        pd.DataFrame(failed).to_csv(a.output_dir / "failed_videos.csv", index=False)
    if not ok_rows:
        raise SystemExit("Tidak ada video yang berhasil diekstrak. Lihat failed_videos.csv")

    # ---- gabungkan -------------------------------------------------------
    rows = df.loc[[i for i, _ in ok_rows]].reset_index(drop=True)
    n = len(ok_rows)
    X = np.zeros((n, TARGET, N_FEAT), dtype=np.float32)
    comp = np.zeros((n, TARGET, 4), dtype=np.uint8)
    vis = np.zeros((n, TARGET, N_POSE), dtype=np.float32)
    fmask = np.zeros((n, TARGET), dtype=np.uint8)
    res = np.zeros((n, 2), dtype=np.int32)
    for j, (i, cfile) in enumerate(ok_rows):
        d = np.load(cfile)
        X[j], comp[j], vis[j] = d["X"], d["comp"], d["vis"]
        res[j] = (int(d["width"]), int(d["height"]))
        fmask[j] = (np.array(json.loads(rows.loc[j, "indices"])) >= 0).astype(np.uint8)

    label_names = np.array(sorted(rows["label"].unique()))
    y = np.array([list(label_names).index(l) for l in rows["label"]], dtype=np.int64)

    np.savez_compressed(
        a.output_dir / "features_345.npz",
        X=X, frame_mask=fmask, component_mask=comp, pose_visibility=vis,
        y=y, label_names=label_names, fold=rows["fold"].to_numpy(),
        subject=rows["subject"].to_numpy(), n_frames=rows["n_frames"].to_numpy(),
        resolution=res, files=rows["final_filepath"].to_numpy().astype(str))

    meta = {
        "mediapipe_version": mp_version, "api": api, "size": a.size, "min_conf": a.min_conf,
        "selected_csv": str(a.selected_csv), "n_videos": n, "n_failed": len(failed),
        "layout_slices": SLICES, "component_order": COMPONENTS, "lips_indices": lips,
        "coords": "x,y,z mentah (belum dinormalisasi)",
    }
    (a.output_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # ---- ringkasan deteksi ------------------------------------------------
    valid = fmask.astype(bool)
    print(f"\nTensor X: {X.shape} | video berhasil: {n} | gagal: {len(failed)}")
    print("Tingkat deteksi pada frame valid:")
    for c, name in enumerate(COMPONENTS):
        print(f"  {name:<11}: {comp[..., c][valid].mean():.1%}")
    print(f"Resolusi unik: {sorted({tuple(r) for r in res.tolist()})}")
    print(f"Tersimpan: {a.output_dir / 'features_345.npz'}")


if __name__ == "__main__":
    main()