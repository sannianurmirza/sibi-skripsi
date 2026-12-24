"""
Engine inferensi & pemrosesan real-time untuk perbandingan 2 model SIBI terbaik:
  1. d01_dup : D01_m11_dup_s2024   (M11 + Duplicate N<30, Pooled Acc 97.23%)
  2. a00_pad : A00_m11_reference_s7 (M11 + Zero-Pad  N<30, Pooled Acc 96.78%)

Pipeline preprocessing 100% konsisten dengan training:
  MediaPipe Holistic (legacy 0.10.21) -> Normalisasi 30 frame ->
  Interpolasi celah pendek (max_gap=3) -> Normalisasi spasial relatif bahu ->
  [Cabang dup jika N<30 & short_mode=='duplicate'] ->
  Ekstraksi 414 fitur Hands+Pose(+HandLocal+Velocity) & 15 fitur Lips(Geo+Dyn+Vel) ->
  Z-score per fold -> Ensemble 5-fold MultimodalBiLSTMAttn.
"""
from __future__ import annotations

import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

BASE = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = BASE / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from preprocess_features import (
    N_FEAT,
    N_POINTS,
    POINT_COMP,
    POSE_OFFSET,
    POSE_UPPER,
    T,
    interpolate_short_gaps,
    spatial_normalize,
)
from train_multimodal_attention import (
    HP_POINTS,
    KEY_LIP_LANDMARKS,
    MultimodalBiLSTMAttn,
    compute_hand_angles_3d,
    compute_temporal_velocity,
)

ARTIFACTS_DIR = BASE / "web" / "artifacts"
DEFAULT_BUNDLES = [
    ARTIFACTS_DIR / "d01_dup_bundle.pt",
    ARTIFACTS_DIR / "a00_pad_bundle.pt",
    ARTIFACTS_DIR / "d01_aug_bundle.pt",
    ARTIFACTS_DIR / "d01_aug_reg_bundle.pt",
    ARTIFACTS_DIR / "kata_d01_ang_rot15_bundle.pt",
]

TASK_SPECS: dict[str, dict[str, Any]] = {
    "kata": {
        "label": "Kata SIBI",
        "default_model": "kata_d01_ang_rot15",
        "bundles": DEFAULT_BUNDLES,
    },
    "affix": {
        "label": "Imbuhan / Affix SIBI",
        "default_model": "affix_d01_ang_rot15",
        "bundles": [
            ARTIFACTS_DIR / "affix_d01_dup_bundle.pt",
            ARTIFACTS_DIR / "affix_a00_pad_bundle.pt",
            ARTIFACTS_DIR / "affix_d01_ang_bundle.pt",
            ARTIFACTS_DIR / "affix_d01_ang_rot15_bundle.pt",
        ],
    },
    "alphabet": {
        "label": "Alfabet SIBI",
        "default_model": "alphabet_d01_ang_rot15",
        "bundles": [
            ARTIFACTS_DIR / "alphabet_d01_dup_bundle.pt",
            ARTIFACTS_DIR / "alphabet_a00_pad_bundle.pt",
            ARTIFACTS_DIR / "alphabet_d01_ang_bundle.pt",
            ARTIFACTS_DIR / "alphabet_d01_ang_rot15_bundle.pt",
        ],
    },
    "number": {
        "label": "Angka / Number SIBI",
        "default_model": "number_d01_ang_rot15",
        "bundles": [
            ARTIFACTS_DIR / "number_d01_dup_bundle.pt",
            ARTIFACTS_DIR / "number_a00_pad_bundle.pt",
            ARTIFACTS_DIR / "number_d01_ang_rot15_bundle.pt",
        ],
    },
}


def _pad_to_square(frame: np.ndarray) -> np.ndarray:
    """Samakan rasio aspek menjadi 1:1 persegi (seperti dataset 800x800..1000x1000) tanpa distorsi Y/X."""
    h, w = frame.shape[:2]
    if h == w:
        return frame
    size = max(h, w)
    top = (size - h) // 2
    bottom = size - h - top
    left = (size - w) // 2
    right = size - w - left
    return cv2.copyMakeBorder(frame, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(0, 0, 0))


def _pack_holistic_result(res: Any, lips_indices: list[int]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Konversi hasil mp.solutions.holistic.process() -> (vec345, comp_mask4, overlay_2d)."""
    vec = np.zeros(N_FEAT, dtype=np.float32)
    comp = np.zeros(4, dtype=np.uint8)
    overlay: dict[str, Any] = {
        "left_hand": None,
        "right_hand": None,
        "pose_upper": None,
        "lips": None,
    }

    if res.left_hand_landmarks and len(res.left_hand_landmarks.landmark) == 21:
        pts = np.array([[p.x, p.y, p.z] for p in res.left_hand_landmarks.landmark], dtype=np.float32)
        vec[0:63] = pts.reshape(-1)
        comp[0] = 1
        overlay["left_hand"] = [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in pts]

    if res.right_hand_landmarks and len(res.right_hand_landmarks.landmark) == 21:
        pts = np.array([[p.x, p.y, p.z] for p in res.right_hand_landmarks.landmark], dtype=np.float32)
        vec[63:126] = pts.reshape(-1)
        comp[1] = 1
        overlay["right_hand"] = [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in pts]

    if res.pose_landmarks and len(res.pose_landmarks.landmark) == 33:
        pts = np.array([[p.x, p.y, p.z] for p in res.pose_landmarks.landmark], dtype=np.float32)
        vec[126:225] = pts.reshape(-1)
        comp[2] = 1
        overlay["pose_upper"] = [
            [round(float(pts[i, 0]), 3), round(float(pts[i, 1]), 3)] for i in POSE_UPPER
        ]

    if res.face_landmarks and len(res.face_landmarks.landmark) > max(lips_indices):
        lms = res.face_landmarks.landmark
        pts = np.array([[lms[i].x, lms[i].y, lms[i].z] for i in lips_indices], dtype=np.float32)
        vec[225:345] = pts.reshape(-1)
        comp[3] = 1
        overlay["lips"] = [
            [round(float(lms[i].x), 3), round(float(lms[i].y), 3)] for i in KEY_LIP_LANDMARKS
        ]

    return vec, comp, overlay


def _extract_features_single(
    X_norm: np.ndarray,
    det_mask: np.ndarray,
    frame_mask: np.ndarray,
    lips_indices: list[int],
    cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Ekstrak fitur (1, 30, F) dan valid mask (1, 30, F) identik dengan train_multimodal_attention.py."""
    use_z = not cfg.get("no_z", False)
    add_velocity = bool(cfg.get("add_velocity", True))
    add_hand_local = bool(cfg.get("add_hand_local", True))
    add_hand_angles = bool(cfg.get("add_hand_angles", False))
    lips_mode = cfg.get("lips_mode", "geo")

    N = 1
    P_all = X_norm.reshape(N, T, N_POINTS, 3)
    P = P_all[:, :, HP_POINTS]
    if not use_z:
        P = P[..., :2]
    C = P.shape[-1]
    fmb = frame_mask.astype(bool)
    det_pt = det_mask[:, :, POINT_COMP[HP_POINTS]].astype(bool) & fmb[:, :, None]
    valid = np.repeat(det_pt[..., None], C, axis=-1).reshape(N, T, -1)
    X_hp = P.reshape(N, T, -1).astype(np.float32)

    parts_x = [X_hp]
    parts_v = [valid]

    if add_hand_local:
        for comp_idx, (s, e) in enumerate([(0, 21), (21, 42)]):
            h = P_all[:, :, s:e, :]
            hm = det_mask[:, :, comp_idx].astype(bool) & fmb
            palm = (
                np.linalg.norm(h[:, :, 5, :2] - h[:, :, 0, :2], axis=-1)
                + np.linalg.norm(h[:, :, 9, :2] - h[:, :, 0, :2], axis=-1)
                + np.linalg.norm(h[:, :, 17, :2] - h[:, :, 0, :2], axis=-1)
            ) / 3.0
            scale = palm.clip(min=0.05)[:, :, None, None]
            h_use = h if use_z else h[..., :2]
            rel = ((h_use[:, :, 1:, :] - h_use[:, :, 0:1, :]) / scale).reshape(N, T, -1).astype(np.float32)
            rel_v = np.repeat(hm[..., None], rel.shape[-1], axis=-1)
            rel *= rel_v
            parts_x.append(rel)
            parts_v.append(rel_v)

    if add_hand_angles:
        for comp_idx, (s, e) in enumerate([(0, 21), (21, 42)]):
            h = P_all[:, :, s:e, :]
            hm = det_mask[:, :, comp_idx].astype(bool) & fmb
            ang = compute_hand_angles_3d(h)
            ang_v = np.repeat(hm[..., None], ang.shape[-1], axis=-1)
            ang *= ang_v
            parts_x.append(ang)
            parts_v.append(ang_v)

    if add_velocity:
        vel, vel_valid = compute_temporal_velocity(X_hp, valid)
        parts_x.append(vel)
        parts_v.append(vel_valid)

    X_hp_full = np.concatenate(parts_x, axis=-1)
    v_hp_full = np.concatenate(parts_v, axis=-1)

    # Fitur bibir
    if lips_mode == "none":
        X_l = np.zeros((N, T, 0), dtype=np.float32)
        v_l = np.zeros((N, T, 0), dtype=bool)
    else:
        lips = P_all[:, :, 75:115, :]
        det_lips = det_mask[:, :, 3].astype(bool) & fmb
        idx_map = {lm: i for i, lm in enumerate(lips_indices)}

        def get_xy(lm: int) -> np.ndarray:
            return lips[:, :, idx_map[lm], :2]

        w_out = np.linalg.norm(get_xy(291) - get_xy(61), axis=-1).clip(min=1e-4)
        mar_in = np.linalg.norm(get_xy(14) - get_xy(13), axis=-1) / w_out
        mar_out = np.linalg.norm(get_xy(17) - get_xy(0), axis=-1) / w_out
        mar_l = np.linalg.norm(get_xy(87) - get_xy(82), axis=-1) / w_out
        mar_r = np.linalg.norm(get_xy(317) - get_xy(312), axis=-1) / w_out
        w_in_ratio = np.linalg.norm(get_xy(308) - get_xy(78), axis=-1) / w_out
        geo = np.stack([mar_in, mar_out, mar_l, mar_r, w_in_ratio], axis=-1).astype(np.float32)
        v5 = np.repeat(det_lips[..., None], 5, axis=-1)
        geo *= v5

        geo_dyn = np.zeros_like(geo)
        m = det_lips[0]
        if m.any():
            geo_dyn[0, m] = geo[0, m] - geo[0, m].mean(axis=0, keepdims=True)
        geo_vel, v_vel = compute_temporal_velocity(geo, v5)

        if lips_mode == "geo":
            X_l = np.concatenate([geo, geo_dyn, geo_vel], axis=-1).astype(np.float32)
            v_l = np.concatenate([v5, v5, v_vel], axis=-1)
        else:
            X_l = np.concatenate([geo_dyn, geo_vel], axis=-1).astype(np.float32)
            v_l = np.concatenate([v5, v_vel], axis=-1)

    return np.concatenate([X_hp_full, X_l], axis=-1), np.concatenate([v_hp_full, v_l], axis=-1)


class LoadedEnsemble:
    """Satu model SIBI (ensemble 5 fold) siap inferensi cepat di GPU/CPU."""

    def __init__(self, bundle_path: Path, device: torch.device):
        bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
        self.model_key: str = bundle["model_key"]
        self.run_name: str = bundle["run_name"]
        self.display_name: str = bundle["display_name"]
        self.short_desc: str = bundle["short_desc"]
        self.short_mode: str = bundle["short_mode"]
        self.label_names: list[str] = list(bundle["label_names"])
        self.lips_indices: list[int] = list(bundle["lips_indices"])
        self.metrics: dict[str, Any] = dict(bundle["metrics"])
        self.config: dict[str, Any] = dict(bundle["config"])
        self.device = device

        cfg = self.config
        self.fold_models: list[tuple[MultimodalBiLSTMAttn, np.ndarray, np.ndarray]] = []
        for fdata in bundle["folds"]:
            model = MultimodalBiLSTMAttn(
                hp_dim=int(cfg["hp_dim"]),
                lips_dim=int(cfg["lips_dim"]),
                n_classes=int(cfg["n_classes"]),
                fusion=cfg["fusion"],
                hidden=int(cfg["hidden"]),
                lips_hidden=int(cfg["lips_hidden"]),
                layers=int(cfg["layers"]),
                dropout=float(cfg["dropout"]),
                lips_dropout=float(cfg["lips_dropout"]),
                attention=not bool(cfg.get("no_attention", False)),
                use_conv=bool(cfg.get("use_conv", False)),
            ).to(device)
            model.load_state_dict(fdata["state_dict"])
            model.eval()
            mean = np.asarray(fdata["mean"], dtype=np.float32)
            std = np.asarray(fdata["std"], dtype=np.float32)
            self.fold_models.append((model, mean, std))

    def info(self) -> dict[str, Any]:
        return {
            "model_key": self.model_key,
            "run_name": self.run_name,
            "display_name": self.display_name,
            "short_desc": self.short_desc,
            "short_mode": self.short_mode,
            "metrics": self.metrics,
            "n_folds": len(self.fold_models),
            "n_classes": len(self.label_names),
            "feature_dim": self.config["total_dim"],
        }

    def predict_from_norm(
        self,
        X_norm: np.ndarray,
        det_mask: np.ndarray,
        frame_mask: np.ndarray,
        top_k: int = 3,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()

        Xn = X_norm.copy()
        dm = det_mask.copy()
        fm = frame_mask.copy()

        L = int(fm[0].sum())
        if L < 1:
            return {
                "model_key": self.model_key,
                "display_name": self.display_name,
                "run_name": self.run_name,
                "short_mode": self.short_mode,
                "predicted_word": None,
                "confidence": 0.0,
                "top_k": [],
                "attention_weights": [0.0] * T,
                "lip_gate_mean": 0.0,
                "fold_agreement": "0/5",
                "n_frames_effective": 0,
                "latency_ms": 0.0,
            }

        # Jika mode duplicate dan video < 30 frame: persis seperti make_short_variants.py
        if self.short_mode == "duplicate" and L < T:
            idx = np.round(np.linspace(0, L - 1, T)).astype(int)
            Xn[0] = Xn[0, idx]
            dm[0] = dm[0, idx]
            fm[0] = 1
            L_eff = T
        else:
            L_eff = L

        X_all, valid_all = _extract_features_single(Xn, dm, fm, self.lips_indices, self.config)
        lengths_t = torch.tensor([L_eff], dtype=torch.long, device=self.device)

        probs_sum = np.zeros(len(self.label_names), dtype=np.float64)
        attn_sum = np.zeros(T, dtype=np.float64)
        gate_vals: list[float] = []
        fold_preds: list[int] = []

        with torch.no_grad():
            for model, mean, std in self.fold_models:
                Xs = ((X_all - mean) / std) * valid_all
                x_t = torch.from_numpy(Xs.astype(np.float32)).to(self.device)
                logits, alpha = model(x_t, lengths_t)
                probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
                probs_sum += probs
                attn_sum += alpha[0].cpu().numpy()
                fold_preds.append(int(probs.argmax()))
                if getattr(model, "last_gate", None) is not None:
                    g = model.last_gate[0, :L_eff].mean().item()
                    gate_vals.append(float(g))

        n_folds = len(self.fold_models)
        avg_probs = probs_sum / n_folds
        avg_attn = attn_sum / n_folds
        top_indices = np.argsort(avg_probs)[::-1][:top_k]
        best_idx = int(top_indices[0])
        agree_cnt = sum(1 for p in fold_preds if p == best_idx)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "model_key": self.model_key,
            "display_name": self.display_name,
            "run_name": self.run_name,
            "short_mode": self.short_mode,
            "predicted_word": self.label_names[best_idx],
            "confidence": round(float(avg_probs[best_idx]), 4),
            "top_k": [
                {"word": self.label_names[int(i)], "confidence": round(float(avg_probs[int(i)]), 4)}
                for i in top_indices
            ],
            "attention_weights": [round(float(v), 4) for v in avg_attn],
            "lip_gate_mean": round(float(np.mean(gate_vals)) if gate_vals else 0.0, 4),
            "fold_agreement": f"{agree_cnt}/{n_folds}",
            "n_frames_effective": int(L_eff),
            "latency_ms": round(latency_ms, 2),
        }


class DualModelEngine:
    """Memuat seluruh model ensemble untuk Kata (29 kelas) & Imbuhan/Affix (18 kelas)."""

    def __init__(self, bundle_paths: list[Path] | None = None, device_str: str = "auto"):
        if device_str == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device_str)

        self.tasks: dict[str, dict[str, LoadedEnsemble]] = {}
        self.task_label_names: dict[str, list[str]] = {}
        self.task_default_model: dict[str, str] = {}

        if bundle_paths is not None:
            loaded: dict[str, LoadedEnsemble] = {}
            for p in bundle_paths:
                if not p.exists():
                    raise FileNotFoundError(
                        f"Bundle tidak ditemukan: {p}. Jalankan scripts/export_inference_bundle.py terlebih dahulu."
                    )
                ens = LoadedEnsemble(p, self.device)
                loaded[ens.model_key] = ens
            self.tasks["kata"] = loaded
            first = next(iter(loaded.values()))
            self.task_label_names["kata"] = first.label_names
            self.task_default_model["kata"] = first.model_key
        else:
            for tkey, tspec in TASK_SPECS.items():
                loaded = {}
                for p in tspec["bundles"]:
                    if p.exists():
                        ens = LoadedEnsemble(p, self.device)
                        loaded[ens.model_key] = ens
                    elif tkey == "kata":
                        raise FileNotFoundError(
                            f"Bundle wajib tidak ditemukan: {p}. Jalankan scripts/export_inference_bundle.py terlebih dahulu."
                        )
                if loaded:
                    self.tasks[tkey] = loaded
                    first = next(iter(loaded.values()))
                    self.task_label_names[tkey] = first.label_names
                    def_m = tspec["default_model"]
                    self.task_default_model[tkey] = def_m if def_m in loaded else first.model_key

        self.models = self.tasks["kata"]
        first_any = next(iter(self.models.values()))
        self.label_names = first_any.label_names
        self.lips_indices = first_any.lips_indices

        # Warmup CUDA/CPU agar inferensi pertama tidak lambat
        dummy_x = np.zeros((1, T, N_FEAT), dtype=np.float32)
        dummy_d = np.ones((1, T, 4), dtype=np.uint8)
        dummy_f = np.ones((1, T), dtype=np.uint8)
        for tmodels in self.tasks.values():
            for ens in tmodels.values():
                ens.predict_from_norm(dummy_x, dummy_d, dummy_f)

    def metadata(self) -> dict[str, Any]:
        tasks_meta = {}
        for tkey, tmodels in self.tasks.items():
            tasks_meta[tkey] = {
                "task": tkey,
                "label": TASK_SPECS.get(tkey, {}).get("label", tkey),
                "default_model": self.task_default_model[tkey],
                "label_names": self.task_label_names[tkey],
                "n_classes": len(self.task_label_names[tkey]),
                "models": [m.info() for m in tmodels.values()],
            }
        return {
            "device": str(self.device),
            "cuda_available": torch.cuda.is_available(),
            "default_task": "kata",
            "available_tasks": list(self.tasks.keys()),
            "tasks": tasks_meta,
            "label_names": self.label_names,
            "n_classes": len(self.label_names),
            "models": [m.info() for m in self.models.values()],
        }

    def preprocess_sequence(
        self,
        raw_vecs: list[np.ndarray],
        comp_masks: list[np.ndarray],
        max_gap: int = 3,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
        """Normalisasi deret landmark mentah (panjang N bebas) -> (X_norm, det_mask, frame_mask, quality)."""
        n_raw = len(raw_vecs)
        if n_raw == 0:
            raise ValueError("Tidak ada frame yang diproses.")

        X = np.zeros((1, T, N_FEAT), dtype=np.float32)
        comp = np.zeros((1, T, 4), dtype=np.uint8)
        fm = np.zeros((1, T), dtype=np.uint8)

        if n_raw > T:
            idx = np.round(np.linspace(0, n_raw - 1, T)).astype(int)
            for t, i in enumerate(idx):
                X[0, t] = raw_vecs[int(i)]
                comp[0, t] = comp_masks[int(i)]
            fm[0, :] = 1
            L_valid = T
        else:
            for t in range(n_raw):
                X[0, t] = raw_vecs[t]
                comp[0, t] = comp_masks[t]
            fm[0, :n_raw] = 1
            L_valid = n_raw

        X_interp, interp_mask = interpolate_short_gaps(X, comp, fm, max_gap=max_gap)
        det_eff = np.clip(comp + interp_mask, 0, 1).astype(np.uint8)
        X_norm, det_mask, n_failed = spatial_normalize(X_interp, det_eff, fm)

        c_valid = det_mask[0, :L_valid]
        any_hand = ((c_valid[:, 0] == 1) | (c_valid[:, 1] == 1)).mean()
        quality = {
            "n_raw_frames": int(n_raw),
            "n_used_frames": int(L_valid),
            "left_hand_pct": round(float(c_valid[:, 0].mean() * 100), 1),
            "right_hand_pct": round(float(c_valid[:, 1].mean() * 100), 1),
            "any_hand_pct": round(float(any_hand * 100), 1),
            "pose_pct": round(float(c_valid[:, 2].mean() * 100), 1),
            "lips_pct": round(float(c_valid[:, 3].mean() * 100), 1),
            "failed_shoulder_frames": int(n_failed),
        }
        return X_norm, det_mask, fm, quality

    def predict_both(
        self,
        raw_vecs: list[np.ndarray],
        comp_masks: list[np.ndarray],
        top_k: int = 3,
        task: str = "kata",
        max_gap: int = 3,
    ) -> dict[str, Any]:
        if task not in self.tasks:
            raise ValueError(f"Mode tugas tidak tersedia: {task}. Tersedia: {list(self.tasks.keys())}")
        t0 = time.perf_counter()
        X_norm, det_mask, fm, quality = self.preprocess_sequence(raw_vecs, comp_masks, max_gap=max_gap)

        results: dict[str, Any] = {}
        for key, ens in self.tasks[task].items():
            results[key] = ens.predict_from_norm(X_norm, det_mask, fm, top_k=top_k)

        keys = list(results.keys())
        words = [results[k]["predicted_word"] for k in keys if results[k]["predicted_word"] is not None]
        n_models = len(keys)
        agreement = len(words) == n_models and len(set(words)) == 1 and n_models > 0

        majority_word: str | None = None
        majority_count = 0
        if words:
            counts: dict[str, int] = {}
            for w in words:
                counts[w] = counts.get(w, 0) + 1
            best_w, best_c = max(counts.items(), key=lambda kv: kv[1])
            majority_word = best_w
            majority_count = best_c

        return {
            "task": task,
            "models": results,
            "n_models": n_models,
            "agreement": agreement,
            "agreed_word": words[0] if agreement else None,
            "majority_word": majority_word,
            "majority_count": majority_count,
            "detection_quality": quality,
            "total_inference_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def predict_video_file(self, video_path: Path, mirror: bool = False, task: str = "kata") -> dict[str, Any]:
        """Ekstraksi MediaPipe Holistic secara berurutan pada file video, lalu prediksi semua model pada task aktif."""
        if task not in self.tasks:
            raise ValueError(f"Mode tugas tidak tersedia: {task}. Tersedia: {list(self.tasks.keys())}")
        import mediapipe as mp

        t0 = time.perf_counter()
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Gagal membuka file video: {video_path.name}")

        frames_rgb: list[np.ndarray] = []
        max_read_frames = 300  # pengaman jika user upload video terlalu panjang (~10 detik)
        while len(frames_rgb) < max_read_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if mirror:
                frame = cv2.flip(frame, 1)
            frame = _pad_to_square(frame)
            frames_rgb.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()

        if not frames_rgb:
            raise RuntimeError("Video tidak memiliki frame yang dapat dibaca.")

        raw_vecs: list[np.ndarray] = []
        comp_masks: list[np.ndarray] = []

        with mp.solutions.holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as holistic:
            for rgb in frames_rgb:
                rgb.flags.writeable = False
                res = holistic.process(rgb)
                vec, comp, _ = _pack_holistic_result(res, self.lips_indices)
                raw_vecs.append(vec)
                comp_masks.append(comp)

        t_mp = (time.perf_counter() - t0) * 1000.0
        out = self.predict_both(raw_vecs, comp_masks, top_k=3, task=task)
        out["mediapipe_ms"] = round(t_mp, 1)
        out["total_ms"] = round(t_mp + out["total_inference_ms"], 1)
        return out


TRACKING_PROFILES: dict[str, dict[str, Any]] = {
    "standard": {
        "min_det": 0.50,
        "min_track": 0.50,
        "preroll": 4,
        "max_gap": 3,
        "drop_grace": 0,
    },
    "enhanced": {
        "min_det": 0.40,
        "min_track": 0.35,
        "preroll": 6,
        "max_gap": 5,
        "drop_grace": 3,
    },
}


class RealtimeSession:
    """Sesi real-time per koneksi WebSocket dengan MediaPipe Holistic stateful + 2 mode deteksi."""

    def __init__(self, engine: DualModelEngine, tracking_profile: str = "standard"):
        self.engine = engine
        self.tracking_profile: str = tracking_profile if tracking_profile in TRACKING_PROFILES else "standard"
        self.holistic = None
        self.max_gap: int = 3
        self.drop_grace: int = 0
        self.drop_streak: int = 0
        self.preroll: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=4)
        self._apply_tracking_profile(self.tracking_profile)

        # Konfigurasi yang bisa diubah dinamis dari UI
        self.task: str = "kata"  # 'kata' (29 kelas) atau 'affix' (18 kelas)
        self.mode: str = "auto_segment"  # 'auto_segment' atau 'sliding_window'
        self.conf_threshold: float = 0.65
        self.mirror: bool = False
        self.commit_source: str = self.engine.task_default_model.get("kata", "d01_dup")

        # Parameter Auto-Segmentation (dikalibrasi ke distribusi gerak 29 kata, termasuk kata halus spt pak/ibu/saya/pulpen)
        self.min_segment_frames = 8
        self.max_segment_frames = 60
        self.end_patience_frames = 8
        self.motion_start_thresh = 0.0055
        self.motion_stop_thresh = 0.0032
        self.segment_vecs: list[np.ndarray] = []
        self.segment_comps: list[np.ndarray] = []
        self.state: str = "idle"  # idle | recording | cooldown | manual_recording
        self.still_frames: int = 0
        self.active_streak: int = 0
        self.cooldown_frames: int = 0

        # Mode Rekam Manual sekali tekan (~2.5 detik)
        self.manual_target_frames: int = 36
        self.manual_active: bool = False
        self.manual_vecs: list[np.ndarray] = []
        self.manual_comps: list[np.ndarray] = []

        # Parameter Sliding Window
        self.window_size = 32
        self.stride = 5
        self.stability_required = 2
        self.win_vecs: deque[np.ndarray] = deque(maxlen=self.window_size)
        self.win_comps: deque[np.ndarray] = deque(maxlen=self.window_size)
        self.frame_counter: int = 0
        self.last_slide_word: str | None = None
        self.slide_streak: int = 0
        self.slide_cooldown: int = 0

        # Tracking gerak tangan
        self.prev_hand_xy: np.ndarray | None = None
        self.last_prediction: dict[str, Any] | None = None

    def _apply_tracking_profile(self, profile: str) -> None:
        import mediapipe as mp

        if self.holistic is not None:
            try:
                self.holistic.close()
            except Exception:
                pass
        p = TRACKING_PROFILES[profile]
        self.tracking_profile = profile
        self.max_gap = int(p["max_gap"])
        self.drop_grace = int(p["drop_grace"])
        self.drop_streak = 0
        self.preroll = deque(maxlen=int(p["preroll"]))
        self.holistic = mp.solutions.holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=float(p["min_det"]),
            min_tracking_confidence=float(p["min_track"]),
        )

    def update_config(self, cfg: dict[str, Any]) -> None:
        if "tracking_profile" in cfg and cfg["tracking_profile"] in TRACKING_PROFILES:
            if cfg["tracking_profile"] != self.tracking_profile:
                self._apply_tracking_profile(cfg["tracking_profile"])
                self.reset_buffers()
        if "task" in cfg and cfg["task"] in self.engine.tasks:
            if cfg["task"] != self.task:
                self.task = cfg["task"]
                self.reset_buffers()
                valid_after = set(self.engine.tasks[self.task].keys()) | {"agree", "majority"}
                if self.commit_source not in valid_after:
                    self.commit_source = self.engine.task_default_model[self.task]
        if "mode" in cfg and cfg["mode"] in ("auto_segment", "sliding_window"):
            if cfg["mode"] != self.mode:
                self.mode = cfg["mode"]
                self.reset_buffers()
        if "conf_threshold" in cfg:
            self.conf_threshold = float(np.clip(float(cfg["conf_threshold"]), 0.2, 0.98))
        if "mirror" in cfg:
            self.mirror = bool(cfg["mirror"])
        valid_sources = set(self.engine.tasks[self.task].keys()) | {"agree", "majority"}
        if "commit_source" in cfg and cfg["commit_source"] in valid_sources:
            self.commit_source = cfg["commit_source"]

    def start_manual_record(self, target_frames: int = 36) -> None:
        self.reset_buffers()
        self.manual_target_frames = max(12, min(60, int(target_frames)))
        self.manual_active = True
        self.manual_vecs.clear()
        self.manual_comps.clear()
        self.state = "manual_recording"

    def reset_buffers(self) -> None:
        self.preroll.clear()
        self.segment_vecs.clear()
        self.segment_comps.clear()
        self.manual_active = False
        self.manual_vecs.clear()
        self.manual_comps.clear()
        self.state = "idle"
        self.still_frames = 0
        self.active_streak = 0
        self.cooldown_frames = 0
        self.drop_streak = 0
        self.win_vecs.clear()
        self.win_comps.clear()
        self.frame_counter = 0
        self.last_slide_word = None
        self.slide_streak = 0
        self.slide_cooldown = 0
        self.prev_hand_xy = None

    def close(self) -> None:
        try:
            self.holistic.close()
        except Exception:
            pass

    def _compute_hand_motion(self, vec: np.ndarray, comp: np.ndarray) -> float:
        """Hitung besar gerakan rata-rata tangan (x, y) antar-frame."""
        pts = []
        if comp[0] == 1:
            pts.append(vec[0:63].reshape(21, 3)[:, :2])
        if comp[1] == 1:
            pts.append(vec[63:126].reshape(21, 3)[:, :2])
        if not pts:
            self.drop_streak += 1
            if self.drop_streak > self.drop_grace:
                self.prev_hand_xy = None
            return 0.0
        self.drop_streak = 0

        cur = np.zeros((42, 2), dtype=np.float32)
        mask = np.zeros(42, dtype=bool)
        if comp[0] == 1:
            cur[:21] = vec[0:63].reshape(21, 3)[:, :2]
            mask[:21] = True
        if comp[1] == 1:
            cur[21:] = vec[63:126].reshape(21, 3)[:, :2]
            mask[21:] = True

        motion = 0.0
        if self.prev_hand_xy is not None:
            prev_cur, prev_mask = self.prev_hand_xy
            both = mask & prev_mask
            if both.any():
                motion = float(np.linalg.norm(cur[both] - prev_cur[both], axis=-1).mean())
        self.prev_hand_xy = (cur, mask)
        return motion

    def _pick_committed_word(self, pred: dict[str, Any]) -> tuple[str | None, float]:
        models_map = pred["models"]
        if self.commit_source == "agree":
            if pred["agreement"] and pred.get("agreed_word"):
                confs = [m["confidence"] for m in models_map.values()]
                min_conf = min(confs) if confs else 0.0
                if min_conf >= self.conf_threshold:
                    return pred["agreed_word"], min_conf
            return None, 0.0

        if self.commit_source == "majority":
            maj_w = pred.get("majority_word")
            maj_c = int(pred.get("majority_count", 0))
            n_m = int(pred.get("n_models", len(models_map)))
            need = (n_m // 2) + 1
            if maj_w and maj_c >= need:
                confs = [m["confidence"] for m in models_map.values() if m["predicted_word"] == maj_w]
                avg_conf = float(np.mean(confs)) if confs else 0.0
                if avg_conf >= self.conf_threshold:
                    return maj_w, avg_conf
            return None, 0.0

        chosen = models_map.get(self.commit_source)
        if chosen and chosen["predicted_word"] and chosen["confidence"] >= self.conf_threshold:
            return chosen["predicted_word"], chosen["confidence"]
        return None, 0.0

    def process_jpeg(self, jpeg_bytes: bytes) -> dict[str, Any]:
        t0 = time.perf_counter()
        arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            return {"error": "Frame tidak valid"}

        if self.mirror:
            frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        res = self.holistic.process(rgb)
        vec, comp, overlay = _pack_holistic_result(res, self.engine.lips_indices)

        any_hand = bool(comp[0] == 1 or comp[1] == 1)
        has_pose = bool(comp[2] == 1)
        has_lips = bool(comp[3] == 1)
        motion = self._compute_hand_motion(vec, comp)

        prediction: dict[str, Any] | None = None
        committed_word: str | None = None
        committed_conf: float = 0.0
        buffer_len = 0
        buffer_target = self.max_segment_frames

        if self.manual_active:
            self.state = "manual_recording"
            self.manual_vecs.append(vec)
            self.manual_comps.append(comp)
            buffer_len = len(self.manual_vecs)
            buffer_target = self.manual_target_frames
            if buffer_len >= self.manual_target_frames:
                prediction = self.engine.predict_both(
                    self.manual_vecs, self.manual_comps, top_k=3, task=self.task, max_gap=self.max_gap
                )
                self.last_prediction = prediction
                committed_word, committed_conf = self._pick_committed_word(prediction)
                self.manual_active = False
                self.manual_vecs.clear()
                self.manual_comps.clear()
                self.cooldown_frames = 5
                self.state = "cooldown"
        elif self.mode == "auto_segment":
            if self.cooldown_frames > 0:
                self.cooldown_frames -= 1
                self.state = "cooldown"
            elif self.state in ("idle", "cooldown"):
                self.state = "idle"
                self.preroll.append((vec, comp))
                if any_hand and (motion >= self.motion_start_thresh or self.active_streak >= 1):
                    self.active_streak += 1
                    if self.active_streak >= 2:
                        self.state = "recording"
                        self.segment_vecs = [v for v, _ in self.preroll]
                        self.segment_comps = [c for _, c in self.preroll]
                        self.still_frames = 0
                        self.active_streak = 0
                else:
                    self.active_streak = 0

            elif self.state == "recording":
                self.segment_vecs.append(vec)
                self.segment_comps.append(comp)
                if not any_hand:
                    # Pada profil 'enhanced', kedipan drop <= drop_grace frame tidak langsung dianggap berhenti
                    if self.drop_streak > self.drop_grace:
                        self.still_frames += 1
                elif motion < self.motion_stop_thresh:
                    self.still_frames += 1
                else:
                    self.still_frames = 0

                should_finish = (
                    (self.still_frames >= self.end_patience_frames)
                    or (len(self.segment_vecs) >= self.max_segment_frames)
                )
                if should_finish:
                    trim = max(0, self.still_frames - 2)
                    end_idx = len(self.segment_vecs) - trim if trim > 0 else len(self.segment_vecs)
                    seg_v = self.segment_vecs[:end_idx]
                    seg_c = self.segment_comps[:end_idx]
                    if len(seg_v) >= self.min_segment_frames:
                        prediction = self.engine.predict_both(
                            seg_v, seg_c, top_k=3, task=self.task, max_gap=self.max_gap
                        )
                        self.last_prediction = prediction
                        committed_word, committed_conf = self._pick_committed_word(prediction)
                    self.segment_vecs.clear()
                    self.segment_comps.clear()
                    self.preroll.clear()
                    self.still_frames = 0
                    self.cooldown_frames = 5
                    self.state = "cooldown"

            buffer_len = len(self.segment_vecs)
            buffer_target = self.max_segment_frames

        else:  # sliding_window
            self.win_vecs.append(vec)
            self.win_comps.append(comp)
            self.frame_counter += 1
            buffer_len = len(self.win_vecs)
            buffer_target = self.window_size

            if self.slide_cooldown > 0:
                self.slide_cooldown -= 1

            if len(self.win_vecs) >= 12:
                hand_ratio = sum(1 for c in self.win_comps if c[0] == 1 or c[1] == 1) / len(self.win_comps)
                if hand_ratio < 0.25:
                    self.state = "idle"
                    self.last_slide_word = None
                    self.slide_streak = 0
                else:
                    self.state = "detecting"
                    if self.frame_counter % self.stride == 0:
                        prediction = self.engine.predict_both(
                            list(self.win_vecs), list(self.win_comps), top_k=3, task=self.task, max_gap=self.max_gap
                        )
                        self.last_prediction = prediction
                        cand_word, cand_conf = self._pick_committed_word(prediction)
                        if cand_word is not None:
                            if cand_word == self.last_slide_word:
                                self.slide_streak += 1
                            else:
                                self.last_slide_word = cand_word
                                self.slide_streak = 1
                            if self.slide_streak >= self.stability_required and self.slide_cooldown == 0:
                                committed_word = cand_word
                                committed_conf = cand_conf
                                self.slide_cooldown = 14  # ~0.9-1.0 detik cooldown
                                self.slide_streak = 0
                        else:
                            self.last_slide_word = None
                            self.slide_streak = 0
            else:
                self.state = "warming"

        frame_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "type": "frame_result",
            "task": self.task,
            "mode": self.mode,
            "state": self.state,
            "motion": round(motion, 4),
            "buffer_len": buffer_len,
            "buffer_target": buffer_target,
            "detected": {
                "left_hand": bool(comp[0] == 1),
                "right_hand": bool(comp[1] == 1),
                "pose": has_pose,
                "lips": has_lips,
            },
            "overlay": overlay,
            "prediction": prediction,
            "committed_word": committed_word,
            "committed_conf": round(committed_conf, 4),
            "frame_ms": round(frame_ms, 1),
        }
