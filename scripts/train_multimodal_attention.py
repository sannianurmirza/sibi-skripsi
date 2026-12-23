"""
Training Multimodal BiLSTM + Temporal Attention (Hands + Upper Pose + Signer-Invariant Lips)
untuk klasifikasi kata SIBI dengan 5-Fold StratifiedGroupKFold per signer.

Membaca langsung dari features/features_norm.npz (345 fitur) + features/meta.json
agar valid mask (det_mask) dan normalisasi Z-score per fold 100% konsisten dengan baseline
(train_bilstm_attention.py), tanpa kebocoran data dan tanpa titik hilang berubah non-nol.

Perbaikan utama untuk hands + pose + lips + temporal attention:
  1. Representasi fitur bibir signer-invariant (--lips-mode):
     - geo       : 5 fitur geometris mulut (MAR dalam/luar/kiri/kanan, rasio lebar)
                   + 5 video-centered + 5 velocity (total 15 fitur)
     - geo_dyn   : 5 video-centered + 5 velocity saja (10 fitur, bias signer paling rendah)
     - local_dyn : 12 titik kontur kunci bibir dinormalisasi lokal (pusat & lebar mulut),
                   diambil deviasi per-video + velocity (48 fitur)
     - raw       : 40 titik bibir shoulder-norm asli (120 fitur, untuk pembanding)
  2. Arsitektur fusi multimodal (--fusion):
     - concat     : penggabungan langsung ke BiLSTM + Temporal Attention (sama dgn baseline)
     - gated      : proyeksi terpisah (hands+pose vs lips) + Gated Fusion -> BiLSTM + Temporal Attention
     - two_stream : BiLSTM terpisah (utama untuk hands+pose, ringan untuk lips)
                    + Gated Fusion per timestep -> Temporal Attention
  3. Opsi tambahan:
     - --add-velocity    : tambahkan velocity (dx, dy, dz) pada fitur hands+pose
     - --lips-dropout    : dropout khusus cabang bibir (mis. 0.5) agar model tidak overfit ke bibir
     - --label-smoothing : regularisasi ringan pada CrossEntropyLoss (mis. 0.05)

Contoh menjalankan:
  # Cek data & dimensi fitur tanpa training
  python scripts/train_multimodal_attention.py --check-data --lips-mode geo --fusion gated

  # Skenario 1: Perbaikan fitur bibir (geometris + dinamik) + concat + Temporal Attention
  python scripts/train_multimodal_attention.py --lips-mode geo --fusion concat --run-name M01_hpl_geo_concat

  # Skenario 2: Fitur bibir dinamik murni + concat + Temporal Attention
  python scripts/train_multimodal_attention.py --lips-mode geo_dyn --fusion concat --run-name M02_hpl_geodyn_concat

  # Skenario 3: Fitur bibir geometris + Gated Fusion + Temporal Attention
  python scripts/train_multimodal_attention.py --lips-mode geo --fusion gated --lips-dropout 0.5 --run-name M03_hpl_geo_gated

  # Skenario 4: Two-Stream BiLSTM + Gated Fusion + Temporal Attention
  python scripts/train_multimodal_attention.py --lips-mode geo --fusion two_stream --lips-dropout 0.5 --run-name M04_hpl_geo_twostream

  # Skenario 5: Two-Stream / Gated + Velocity hands+pose + label smoothing
  python scripts/train_multimodal_attention.py --lips-mode geo_dyn --fusion gated --add-velocity --label-smoothing 0.05 --lips-dropout 0.5 --run-name M05_hpl_geodyn_gated_vel
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from preprocess_features import (
    N_POINTS,
    POINT_COMP,
    POSE_OFFSET,
    POSE_UPPER,
    T,
    load_norm,
    standardize,
)
from train_bilstm_attention import calc_metrics, set_seed, split_train_val, subset_masks

BASE = Path(r"C:\Users\PENS\Documents\nia\skripshy")
DEFAULT_DATA = BASE / "features" / "features_norm.npz"
DEFAULT_META = BASE / "features" / "meta.json"
DEFAULT_OUT = BASE / "results"

# 12 landmark kontur kunci bibir (8 luar + 4 dalam) pada MediaPipe FaceMesh
KEY_LIP_LANDMARKS = [61, 37, 0, 267, 291, 314, 17, 84, 78, 13, 308, 14]
HP_POINTS = list(range(0, 42)) + [POSE_OFFSET + i for i in POSE_UPPER]  # 49 titik (42 tangan + 7 pose atas)


# ----------------------------------------------------------------------------
# Ekstraksi Fitur Multimodal
# ----------------------------------------------------------------------------
def compute_temporal_velocity(arr: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hitung selisih antar-frame (t - (t-1)); valid hanya jika frame t dan t-1 keduanya valid."""
    vel = np.zeros_like(arr, dtype=np.float32)
    vel_valid = np.zeros_like(valid, dtype=bool)
    vel[:, 1:] = arr[:, 1:] - arr[:, :-1]
    vel_valid[:, 1:] = valid[:, 1:] & valid[:, :-1]
    vel *= vel_valid
    return vel, vel_valid


JOINT_TRIPLETS = [
    (0, 1, 2), (1, 2, 3), (2, 3, 4),        # ibu jari
    (0, 5, 6), (5, 6, 7), (6, 7, 8),        # telunjuk
    (0, 9, 10), (9, 10, 11), (10, 11, 12),  # jari tengah
    (0, 13, 14), (13, 14, 15), (14, 15, 16),  # jari manis
    (0, 17, 18), (17, 18, 19), (18, 19, 20),  # kelingking
]
INTER_FINGER_PAIRS = [
    ((1, 4), (5, 8)),
    ((5, 8), (9, 12)),
    ((9, 12), (13, 16)),
    ((13, 16), (17, 20)),
]
FINGERTIPS = [4, 8, 12, 16, 20]


def compute_hand_angles_3d(h: np.ndarray) -> np.ndarray:
    """Ekstrak 34 fitur geometris 3D invarian rotasi & sudut kamera untuk 1 tangan (N, T, 21, 3):
      - 15 cosinus sudut fleksi sendi jari (MCP, PIP, DIP)
      - 4 cosinus sudut antar-jari bersebelahan (termasuk telunjuk-tengah untuk p vs q)
      - 10 jarak 3D antar-ujung jari ternormalisasi skala telapak 3D
      - 5 jarak 3D ujung jari ke pergelangan ternormalisasi skala telapak 3D
    """
    eps = 1e-6
    feats = []
    for a, b, c in JOINT_TRIPLETS:
        u = h[:, :, a, :] - h[:, :, b, :]
        v = h[:, :, c, :] - h[:, :, b, :]
        nu = np.linalg.norm(u, axis=-1).clip(min=eps)
        nv = np.linalg.norm(v, axis=-1).clip(min=eps)
        cos = np.clip((u * v).sum(axis=-1) / (nu * nv), -1.0, 1.0)
        feats.append(cos)

    for (a1, b1), (a2, b2) in INTER_FINGER_PAIRS:
        u = h[:, :, b1, :] - h[:, :, a1, :]
        v = h[:, :, b2, :] - h[:, :, a2, :]
        nu = np.linalg.norm(u, axis=-1).clip(min=eps)
        nv = np.linalg.norm(v, axis=-1).clip(min=eps)
        cos = np.clip((u * v).sum(axis=-1) / (nu * nv), -1.0, 1.0)
        feats.append(cos)

    palm_3d = (
        np.linalg.norm(h[:, :, 5, :] - h[:, :, 0, :], axis=-1)
        + np.linalg.norm(h[:, :, 9, :] - h[:, :, 0, :], axis=-1)
        + np.linalg.norm(h[:, :, 17, :] - h[:, :, 0, :], axis=-1)
    ) / 3.0
    scale3d = palm_3d.clip(min=0.05)

    for i in range(len(FINGERTIPS)):
        for j in range(i + 1, len(FINGERTIPS)):
            dist = np.linalg.norm(h[:, :, FINGERTIPS[i], :] - h[:, :, FINGERTIPS[j], :], axis=-1) / scale3d
            feats.append(dist)

    for tip in FINGERTIPS:
        dist = np.linalg.norm(h[:, :, tip, :] - h[:, :, 0, :], axis=-1) / scale3d
        feats.append(dist)

    return np.stack(feats, axis=-1).astype(np.float32)


def extract_hands_pose(
    d: dict,
    use_z: bool = True,
    add_velocity: bool = False,
    add_hand_local: bool = False,
    add_hand_angles: bool = False,
):
    """Ambil fitur tangan (42 titik) + pose tubuh atas (7 titik) beserta valid mask-nya.
    Jika add_hand_local=True, tambahkan bentuk tangan lokal (20 titik jari per tangan relatif
    pergelangan tangan, diskalakan rata-rata jarak MCP 5/9/17 agar invarian ukuran telapak).
    Jika add_hand_angles=True, tambahkan 68 fitur sudut sendi & jarak 3D invarian rotasi kamera.
    """
    N = d["X_norm"].shape[0]
    P_all = d["X_norm"].reshape(N, T, N_POINTS, 3)
    P = P_all[:, :, HP_POINTS]
    if not use_z:
        P = P[..., :2]
    C = P.shape[-1]
    fmb = d["frame_mask"].astype(bool)
    det_pt = d["det_mask"][:, :, POINT_COMP[HP_POINTS]].astype(bool) & fmb[:, :, None]
    valid = np.repeat(det_pt[..., None], C, axis=-1).reshape(N, T, -1)
    X_hp = P.reshape(N, T, -1).astype(np.float32)

    parts_x = [X_hp]
    parts_v = [valid]

    if add_hand_local:
        for comp_idx, (s, e) in enumerate([(0, 21), (21, 42)]):
            h = P_all[:, :, s:e, :]  # (N, 30, 21, 3)
            hm = d["det_mask"][:, :, comp_idx].astype(bool) & fmb  # (N, 30)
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
            h = P_all[:, :, s:e, :]  # (N, 30, 21, 3)
            hm = d["det_mask"][:, :, comp_idx].astype(bool) & fmb  # (N, 30)
            ang = compute_hand_angles_3d(h)  # (N, 30, 34)
            ang_v = np.repeat(hm[..., None], ang.shape[-1], axis=-1)
            ang *= ang_v
            parts_x.append(ang)
            parts_v.append(ang_v)

    if add_velocity:
        vel, vel_valid = compute_temporal_velocity(X_hp, valid)
        parts_x.append(vel)
        parts_v.append(vel_valid)

    return np.concatenate(parts_x, axis=-1), np.concatenate(parts_v, axis=-1)


def extract_lips(d: dict, meta_path: Path, lips_mode: str = "geo", use_z: bool = True):
    """Ekstrak fitur bibir sesuai mode dan kembalikan (X_lips (N,30,Fl), valid_lips (N,30,Fl) bool)."""
    N = d["X_norm"].shape[0]
    if lips_mode == "none":
        return np.zeros((N, T, 0), dtype=np.float32), np.zeros((N, T, 0), dtype=bool)
    P = d["X_norm"].reshape(N, T, N_POINTS, 3)
    lips = P[:, :, 75:115, :]  # (N, 30, 40, 3)
    fmb = d["frame_mask"].astype(bool)
    det_lips = d["det_mask"][:, :, 3].astype(bool) & fmb  # (N, 30)

    if lips_mode == "raw":
        arr = lips if use_z else lips[..., :2]
        X_l = arr.reshape(N, T, -1).astype(np.float32)
        valid_l = np.repeat(det_lips[..., None], X_l.shape[-1], axis=-1)
        return X_l * valid_l, valid_l

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    idx_map = {lm: i for i, lm in enumerate(meta["lips_indices"])}

    def get_xy(lm: int) -> np.ndarray:
        return lips[:, :, idx_map[lm], :2]

    w_out = np.linalg.norm(get_xy(291) - get_xy(61), axis=-1).clip(min=1e-4)

    if lips_mode in ("geo", "geo_dyn"):
        # 5 fitur geometris rasio mulut (invarian posisi kepala & lebar bahu)
        mar_in = np.linalg.norm(get_xy(14) - get_xy(13), axis=-1) / w_out
        mar_out = np.linalg.norm(get_xy(17) - get_xy(0), axis=-1) / w_out
        mar_l = np.linalg.norm(get_xy(87) - get_xy(82), axis=-1) / w_out
        mar_r = np.linalg.norm(get_xy(317) - get_xy(312), axis=-1) / w_out
        w_in_ratio = np.linalg.norm(get_xy(308) - get_xy(78), axis=-1) / w_out
        geo = np.stack([mar_in, mar_out, mar_l, mar_r, w_in_ratio], axis=-1).astype(np.float32)  # (N,30,5)
        v5 = np.repeat(det_lips[..., None], 5, axis=-1)
        geo *= v5

        # Per-video centering (hapus bentuk bibir statis signer) + temporal velocity
        geo_dyn = np.zeros_like(geo)
        for i in range(N):
            m = det_lips[i]
            if m.any():
                geo_dyn[i, m] = geo[i, m] - geo[i, m].mean(axis=0, keepdims=True)
        geo_vel, v_vel = compute_temporal_velocity(geo, v5)

        if lips_mode == "geo":
            X_l = np.concatenate([geo, geo_dyn, geo_vel], axis=-1)
            valid_l = np.concatenate([v5, v5, v_vel], axis=-1)
        else:  # geo_dyn
            X_l = np.concatenate([geo_dyn, geo_vel], axis=-1)
            valid_l = np.concatenate([v5, v_vel], axis=-1)
        return X_l.astype(np.float32), valid_l

    if lips_mode == "local_dyn":
        # 12 titik kontur kunci bibir dinormalisasi ke pusat & lebar mulut -> 24 fitur (x,y)
        k_idx = [idx_map[lm] for lm in KEY_LIP_LANDMARKS]
        key_xy = lips[:, :, k_idx, :2]  # (N, 30, 12, 2)
        center = key_xy.mean(axis=2, keepdims=True)
        local_xy = ((key_xy - center) / w_out[:, :, None, None]).reshape(N, T, -1).astype(np.float32)
        v24 = np.repeat(det_lips[..., None], local_xy.shape[-1], axis=-1)
        local_xy *= v24

        loc_dyn = np.zeros_like(local_xy)
        for i in range(N):
            m = det_lips[i]
            if m.any():
                loc_dyn[i, m] = local_xy[i, m] - local_xy[i, m].mean(axis=0, keepdims=True)
        loc_vel, v_vel = compute_temporal_velocity(local_xy, v24)

        X_l = np.concatenate([loc_dyn, loc_vel], axis=-1)  # 48 fitur
        valid_l = np.concatenate([v24, v_vel], axis=-1)
        return X_l.astype(np.float32), valid_l

    raise ValueError(f"lips_mode tidak dikenal: {lips_mode}")


# ----------------------------------------------------------------------------
# Arsitektur Model Multimodal + Temporal Attention
# ----------------------------------------------------------------------------
class TemporalAttentionPool(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.0, enabled: bool = True):
        super().__init__()
        self.enabled = enabled
        if enabled:
            self.att_w = nn.Linear(dim, dim)
            self.att_drop = nn.Dropout(dropout)
            self.att_v = nn.Linear(dim, 1, bias=False)

    def forward(self, out: torch.Tensor, lengths: torch.Tensor):
        T_len = out.size(1)
        mask = torch.arange(T_len, device=out.device)[None, :] < lengths[:, None]
        if self.enabled:
            score = self.att_v(self.att_drop(torch.tanh(self.att_w(out)))).squeeze(-1)
            score = score.masked_fill(~mask, -1e9)
            alpha = torch.softmax(score, dim=1)
        else:
            alpha = mask.float() / mask.sum(1, keepdim=True)
        ctx = (alpha.unsqueeze(-1) * out).sum(1)
        return ctx, alpha


class MultimodalBiLSTMAttn(nn.Module):
    def __init__(
        self,
        hp_dim: int,
        lips_dim: int,
        n_classes: int,
        fusion: str = "gated",
        hidden: int = 128,
        lips_hidden: int = 32,
        layers: int = 2,
        dropout: float = 0.3,
        lips_dropout: float = 0.5,
        attention: bool = True,
        use_conv: bool = False,
    ):
        super().__init__()
        self.hp_dim = hp_dim
        self.lips_dim = lips_dim
        self.fusion = fusion
        self.use_conv = use_conv

        if fusion == "concat":
            self.lstm = nn.LSTM(
                hp_dim + lips_dim,
                hidden,
                num_layers=layers,
                batch_first=True,
                bidirectional=True,
                dropout=dropout if layers > 1 else 0.0,
            )
            d_out = hidden * 2

        elif fusion == "gated":
            # Proyeksi per modalitas dengan kapasitas seimbang + gate residual untuk bibir
            hp_proj_dim = hidden
            self.hp_proj = nn.Sequential(
                nn.Linear(hp_dim, hp_proj_dim),
                nn.LayerNorm(hp_proj_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            if lips_dim > 0:
                lips_proj_dim = lips_hidden
                self.lips_proj = nn.Sequential(
                    nn.Linear(lips_dim, lips_proj_dim),
                    nn.LayerNorm(lips_proj_dim),
                    nn.ReLU(),
                    nn.Dropout(lips_dropout),
                )
                self.lips_gate = nn.Sequential(
                    nn.Linear(hp_proj_dim + lips_proj_dim, lips_proj_dim),
                    nn.Sigmoid(),
                )
                # Inisialisasi bias gate sedikit negatif agar awal training fokus pada sinyal tangan+pose
                nn.init.constant_(self.lips_gate[0].bias, -1.0)
                lstm_in = hp_proj_dim + lips_proj_dim
            else:
                lstm_in = hp_proj_dim

            if use_conv:
                self.temp_conv = nn.Sequential(
                    nn.Conv1d(lstm_in, lstm_in, kernel_size=3, padding=1),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
                self.temp_norm = nn.LayerNorm(lstm_in)

            self.lstm = nn.LSTM(
                lstm_in,
                hidden,
                num_layers=layers,
                batch_first=True,
                bidirectional=True,
                dropout=dropout if layers > 1 else 0.0,
            )
            d_out = hidden * 2

        elif fusion == "two_stream":
            # Stream utama (hands + pose) dan stream sekunder ringan (lips), digabung lewat gate
            self.hp_lstm = nn.LSTM(
                hp_dim,
                hidden,
                num_layers=layers,
                batch_first=True,
                bidirectional=True,
                dropout=dropout if layers > 1 else 0.0,
            )
            d_hp = hidden * 2
            if lips_dim > 0:
                self.lips_in_drop = nn.Dropout(lips_dropout)
                self.lips_lstm = nn.LSTM(
                    lips_dim,
                    lips_hidden,
                    num_layers=1,
                    batch_first=True,
                    bidirectional=True,
                )
                d_l = lips_hidden * 2
                self.lips_to_hp = nn.Sequential(
                    nn.Linear(d_l, d_hp),
                    nn.LayerNorm(d_hp),
                    nn.Tanh(),
                    nn.Dropout(lips_dropout),
                )
                self.fuse_gate = nn.Sequential(
                    nn.Linear(d_hp + d_l, d_hp),
                    nn.Sigmoid(),
                )
                nn.init.constant_(self.fuse_gate[0].bias, -1.5)
            d_out = d_hp

        else:
            raise ValueError(f"fusion tidak dikenal: {fusion}")

        self.pool = TemporalAttentionPool(d_out, dropout=dropout, enabled=attention)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_out, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, n_classes),
        )

    def _run_lstm(self, lstm: nn.LSTM, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        T_len = x.size(1)
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=T_len)
        return out

    def forward(self, x: torch.Tensor, lengths: torch.Tensor):
        self.last_gate = None
        if self.fusion == "concat":
            out = self._run_lstm(self.lstm, x, lengths)
        elif self.fusion == "gated":
            x_hp = x[..., : self.hp_dim]
            h_hp = self.hp_proj(x_hp)
            if self.lips_dim > 0:
                x_l = x[..., self.hp_dim :]
                h_l = self.lips_proj(x_l)
                g = self.lips_gate(torch.cat([h_hp, h_l], dim=-1))
                self.last_gate = g.detach()
                fused = torch.cat([h_hp, g * h_l], dim=-1)
            else:
                fused = h_hp
            if self.use_conv:
                T_len = fused.size(1)
                mask = (torch.arange(T_len, device=fused.device)[None, :] < lengths[:, None]).unsqueeze(-1).float()
                fused = fused * mask
                conv_out = self.temp_conv(fused.transpose(1, 2)).transpose(1, 2)
                fused = self.temp_norm(fused + conv_out) * mask
            out = self._run_lstm(self.lstm, fused, lengths)
        else:  # two_stream
            x_hp = x[..., : self.hp_dim]
            h_hp = self._run_lstm(self.hp_lstm, x_hp, lengths)
            if self.lips_dim > 0:
                x_l = self.lips_in_drop(x[..., self.hp_dim :])
                h_l = self._run_lstm(self.lips_lstm, x_l, lengths)
                g = self.fuse_gate(torch.cat([h_hp, h_l], dim=-1))
                self.last_gate = g.detach()
                out = h_hp + g * self.lips_to_hp(h_l)
            else:
                out = h_hp

        ctx, alpha = self.pool(out, lengths)
        return self.head(ctx), alpha


# ----------------------------------------------------------------------------
# Evaluasi & Training per Fold
# ----------------------------------------------------------------------------
def prepare_fold(d, X_all, valid_all, f: int, seed: int, n_classes: int):
    fold, y, subject = d["fold"], d["y"], d["subject"]
    te = np.where(fold == f)[0]
    rest = np.where(fold != f)[0]
    tr, va = split_train_val(rest, y, subject, seed + int(f))
    assert not (
        set(subject[tr]) & set(subject[va])
        or set(subject[tr]) & set(subject[te])
        or set(subject[va]) & set(subject[te])
    ), "Signer bocor antar train/val/test"

    tr_mask = np.zeros(len(y), dtype=bool)
    tr_mask[tr] = True
    Xs, mean, std = standardize(X_all, valid_all, tr_mask)
    miss = [c for c in range(n_classes) if (y[tr] == c).sum() == 0 or (y[va] == c).sum() == 0]
    return tr, va, te, Xs, miss, mean.astype(np.float32), std.astype(np.float32)


def predict(model, X, L, Y, idx, bs: int = 256, return_gate: bool = False):
    model.eval()
    logits_all, alpha_all, gate_all, loss_sum = [], [], [], 0.0
    crit = nn.CrossEntropyLoss(reduction="sum")
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            b = torch.from_numpy(idx[i : i + bs]).to(X.device)
            lg, al = model(X[b], L[b])
            loss_sum += crit(lg, Y[b]).item()
            logits_all.append(lg.cpu())
            alpha_all.append(al.cpu())
            if return_gate and getattr(model, "last_gate", None) is not None:
                g = model.last_gate
                mask = (torch.arange(g.size(1), device=g.device)[None, :] < L[b][:, None]).unsqueeze(-1).float()
                gate_all.append((g * mask).cpu())
    logits = torch.cat(logits_all)
    probs = torch.softmax(logits, dim=1).numpy()
    alphas = torch.cat(alpha_all).numpy()
    if return_gate:
        gates = torch.cat(gate_all).numpy() if gate_all else None
        return loss_sum / len(idx), probs, alphas, gates
    return loss_sum / len(idx), probs, alphas


def _sample_rotation_matrices_3d(B: int, max_deg: float, device: torch.device) -> torch.Tensor:
    """Bangun matriks rotasi 3D Euler acak (B, 3, 3): yaw ±max_deg, pitch/roll ±0.75*max_deg."""
    rad = max_deg * (np.pi / 180.0)
    yaw = torch.empty(B, device=device).uniform_(-rad, rad)
    pitch = torch.empty(B, device=device).uniform_(-0.75 * rad, 0.75 * rad)
    roll = torch.empty(B, device=device).uniform_(-0.75 * rad, 0.75 * rad)

    cy, sy = torch.cos(yaw), torch.sin(yaw)
    cp, sp = torch.cos(pitch), torch.sin(pitch)
    cr, sr = torch.cos(roll), torch.sin(roll)

    # R = Rz(roll) @ Ry(yaw) @ Rx(pitch)
    r00 = cr * cy
    r01 = cr * sy * sp - sr * cp
    r02 = cr * sy * cp + sr * sp
    r10 = sr * cy
    r11 = sr * sy * sp + cr * cp
    r12 = sr * sy * cp - cr * sp
    r20 = -sy
    r21 = cy * sp
    r22 = cy * cp

    row0 = torch.stack([r00, r01, r02], dim=-1)
    row1 = torch.stack([r10, r11, r12], dim=-1)
    row2 = torch.stack([r20, r21, r22], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)  # (B, 3, 3)


def augment_batch(
    xb: torch.Tensor,
    lb: torch.Tensor,
    time_warp: float = 0.0,
    noise_std: float = 0.0,
    scale_jitter: float = 0.0,
    rot_aug_deg: float = 0.0,
    rot_slices: list[tuple[int, int]] | None = None,
    vb: torch.Tensor | None = None,
    mean_t: torch.Tensor | None = None,
    std_t: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Augmentasi sekuens saat training untuk meningkatkan generalisasi antar-signer & sudut kamera.
    - rot_aug_deg: rotasi 3D acak (yaw/pitch/roll) pada blok koordinat 3D (x,y,z) dalam ruang mentah.
    - time_warp: variasi kecepatan gerakan (mis. 0.2 -> resampling panjang antara 0.8x s.d. 1.2x, maks 30 frame).
    - scale_jitter: skala amplitudo fitur ringan per sampel (mis. 0.05 -> 0.95x s.d. 1.05x).
    - noise_std: Gaussian noise ringan pada frame valid.
    """
    B, T_len, F = xb.shape
    device = xb.device
    out_x = xb
    out_l = lb

    if rot_aug_deg > 0.0 and rot_slices and mean_t is not None and std_t is not None:
        out_x = out_x.clone()
        R_T = _sample_rotation_matrices_3d(B, rot_aug_deg, device).transpose(1, 2)  # (B, 3, 3)
        for s_idx, e_idx in rot_slices:
            seg = out_x[:, :, s_idx:e_idx]
            m_seg = mean_t[s_idx:e_idx]
            sd_seg = std_t[s_idx:e_idx]
            v_seg = vb[:, :, s_idx:e_idx] if vb is not None else (seg != 0)
            raw = (seg * sd_seg + m_seg).reshape(B, T_len, -1, 3)
            rot = torch.matmul(raw, R_T.unsqueeze(1)).reshape(B, T_len, -1)
            seg_new = ((rot - m_seg) / sd_seg) * v_seg.float()
            out_x[:, :, s_idx:e_idx] = seg_new

    if time_warp > 0.0:
        new_x = torch.zeros_like(out_x)
        new_l = lb.clone()
        factors = torch.empty(B, device=device).uniform_(1.0 - time_warp, 1.0 + time_warp)
        for i in range(B):
            L = int(lb[i].item())
            if L <= 2:
                new_x[i, :L] = out_x[i, :L]
                continue
            L_new = max(4, min(T_len, int(round(L * float(factors[i].item())))))
            if L_new == L:
                new_x[i, :L] = out_x[i, :L]
            else:
                seq = out_x[i, :L].transpose(0, 1).unsqueeze(0)
                warped = torch.nn.functional.interpolate(seq, size=L_new, mode="linear", align_corners=True)
                new_x[i, :L_new] = warped.squeeze(0).transpose(0, 1)
                new_l[i] = L_new
        out_x, out_l = new_x, new_l

    mask = (torch.arange(T_len, device=device)[None, :] < out_l[:, None]).unsqueeze(-1).float()
    if scale_jitter > 0.0:
        sc = torch.empty(B, 1, 1, device=device).uniform_(1.0 - scale_jitter, 1.0 + scale_jitter)
        out_x = out_x * sc
    if noise_std > 0.0:
        out_x = out_x + torch.randn_like(out_x) * noise_std
    out_x = out_x * mask
    return out_x, out_l


def train_fold(
    args,
    Xin,
    hp_dim,
    lips_dim,
    lengths,
    y,
    tr,
    va,
    te,
    n_classes,
    device,
    log,
    fold_id=None,
    history_rows=None,
    valid_all=None,
    mean_arr=None,
    std_arr=None,
    rot_slices=None,
):
    X = torch.from_numpy(Xin).to(device)
    L = torch.from_numpy(lengths).to(device)
    Y = torch.from_numpy(y).to(device)
    V = torch.from_numpy(valid_all).to(device) if (args.rot_aug_deg > 0.0 and valid_all is not None) else None
    mean_t = torch.from_numpy(mean_arr).to(device) if (args.rot_aug_deg > 0.0 and mean_arr is not None) else None
    std_t = torch.from_numpy(std_arr).to(device) if (args.rot_aug_deg > 0.0 and std_arr is not None) else None

    model = MultimodalBiLSTMAttn(
        hp_dim=hp_dim,
        lips_dim=lips_dim,
        n_classes=n_classes,
        fusion=args.fusion,
        hidden=args.hidden,
        lips_hidden=args.lips_hidden,
        layers=args.layers,
        dropout=args.dropout,
        lips_dropout=args.lips_dropout,
        attention=not args.no_attention,
        use_conv=args.use_conv,
    ).to(device)

    weight = None
    if args.class_weight:
        cnt = np.bincount(y[tr], minlength=n_classes).clip(min=1)
        weight = torch.tensor(cnt.sum() / (n_classes * cnt), dtype=torch.float32, device=device)

    crit = nn.CrossEntropyLoss(weight=weight, label_smoothing=args.label_smoothing)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=5)

    rng = np.random.default_rng(args.seed)
    best = {"f1": -1.0, "loss": np.inf, "state": None, "epoch": 0}
    bad = 0

    for epoch in range(1, args.epochs + 1):
        # Catat lr pada AWAL epoch (sebelum sched.step) bila --save-history aktif
        lr_awal = float(opt.param_groups[0]["lr"]) if history_rows is not None else None
        model.train()
        perm = tr[rng.permutation(len(tr))]
        tl, nb = 0.0, 0
        tr_correct, tr_total, tr_loss_raw_sum = 0, 0, 0.0
        for i in range(0, len(perm), args.batch_size):
            b = torch.from_numpy(perm[i : i + args.batch_size]).to(device)
            xb = X[b]
            lb = L[b]
            if args.rot_aug_deg > 0.0 or args.time_warp > 0.0 or args.noise_std > 0.0 or args.scale_jitter > 0.0:
                xb, lb = augment_batch(
                    xb,
                    lb,
                    time_warp=args.time_warp,
                    noise_std=args.noise_std,
                    scale_jitter=args.scale_jitter,
                    rot_aug_deg=args.rot_aug_deg,
                    rot_slices=rot_slices,
                    vb=V[b] if V is not None else None,
                    mean_t=mean_t,
                    std_t=std_t,
                )
            # Opsional modality dropout: sesekali nolkan seluruh cabang bibir saat training
            if args.lips_mod_drop > 0.0 and lips_dim > 0:
                keep = (torch.rand(xb.size(0), 1, 1, device=device) >= args.lips_mod_drop).float()
                xb = torch.cat([xb[..., :hp_dim], xb[..., hp_dim:] * keep], dim=-1)
            logits, _ = model(xb, lb)
            loss = crit(logits, Y[b])
            if history_rows is not None:
                with torch.no_grad():
                    ld = logits.detach()
                    tr_correct += int((ld.argmax(1) == Y[b]).sum().item())
                    tr_total += int(Y[b].numel())
                    tr_loss_raw_sum += float(nn.functional.cross_entropy(ld, Y[b], reduction="sum").item())
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += loss.item()
            nb += 1

        vloss, vprob, _ = predict(model, X, L, Y, va)
        vpred = vprob.argmax(1)
        vf1 = f1_score(y[va], vpred, average="macro", zero_division=0)
        vacc = accuracy_score(y[va], vpred)
        sched.step(vf1)

        is_best = False
        if vf1 > best["f1"] + 1e-6 or (abs(vf1 - best["f1"]) <= 1e-6 and vloss < best["loss"]):
            best.update(f1=vf1, loss=vloss, epoch=epoch, state=copy.deepcopy(model.state_dict()))
            bad = 0
            is_best = True
        else:
            bad += 1

        if history_rows is not None:
            history_rows.append(
                {
                    "fold": int(fold_id) if fold_id is not None else -1,
                    "epoch": int(epoch),
                    "lr": lr_awal,
                    "train_loss": float(tl / nb),
                    "train_loss_raw": float(tr_loss_raw_sum / max(tr_total, 1)),
                    "train_acc": float(tr_correct / max(tr_total, 1)),
                    "val_loss": float(vloss),
                    "val_acc": float(vacc),
                    "val_f1": float(vf1),
                    "is_best": bool(is_best),
                }
            )

        if epoch == 1 or epoch % 5 == 0:
            log(
                f"    ep {epoch:>3} | train loss {tl / nb:.4f} | val loss {vloss:.4f} "
                f"acc {vacc:.3f} F1 {vf1:.3f} | lr {opt.param_groups[0]['lr']:.1e}"
            )
        if bad >= args.patience:
            log(f"    early stop di epoch {epoch} (terbaik epoch {best['epoch']}, val F1 {best['f1']:.3f})")
            break

    model.load_state_dict(best["state"])
    _, tprob, talpha, tgate = predict(model, X, L, Y, te, return_gate=True)
    return model, tprob, talpha, tgate, best


# ----------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Multimodal BiLSTM + Temporal Attention (Hands + Pose + Lips).")
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--meta", type=Path, default=DEFAULT_META)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--lips-mode", choices=["geo", "geo_dyn", "local_dyn", "raw", "none"], default="geo")
    ap.add_argument("--fusion", choices=["concat", "gated", "two_stream"], default="gated")
    ap.add_argument("--no-z", action="store_true", help="Pakai x,y saja (tanpa z) untuk hands+pose.")
    ap.add_argument("--add-velocity", action="store_true", help="Tambahkan fitur velocity pada hands+pose.")
    ap.add_argument("--add-hand-local", action="store_true", help="Tambahkan bentuk jari lokal relatif pergelangan tangan.")
    ap.add_argument("--add-hand-angles", action="store_true", help="Tambahkan 68 fitur sudut sendi & jarak 3D invarian rotasi kamera.")
    ap.add_argument("--rot-aug-deg", type=float, default=0.0, help="Augmentasi rotasi 3D (yaw/pitch/roll, derajat) saat train (mis. 15 atau 20).")
    ap.add_argument("--use-conv", action="store_true", help="Tambahkan blok residual Conv1D (k=3) sebelum BiLSTM (mode gated).")
    ap.add_argument("--time-warp", type=float, default=0.0, help="Augmentasi kecepatan temporal saat train (mis. 0.2).")
    ap.add_argument("--noise-std", type=float, default=0.0, help="Gaussian noise saat train (mis. 0.02).")
    ap.add_argument("--scale-jitter", type=float, default=0.0, help="Scale jitter saat train (mis. 0.05).")
    ap.add_argument("--no-attention", action="store_true", help="Ganti temporal attention dengan mean pooling.")
    ap.add_argument("--folds", type=int, nargs="*", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--lips-hidden", type=int, default=32)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--lips-dropout", type=float, default=0.5)
    ap.add_argument("--lips-mod-drop", type=float, default=0.0, help="Probabilitas drop seluruh cabang bibir per sampel.")
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--class-weight", action="store_true")
    ap.add_argument("--save-attention", action="store_true")
    ap.add_argument("--save-gates", action="store_true", help="Simpan aktivasi gate bibir pada data test.")
    ap.add_argument("--save-history", action="store_true", help="Simpan riwayat LR & metrik train/val per epoch ke history.csv.")
    ap.add_argument("--check-data", action="store_true")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    d = load_norm(args.data)
    use_z = not args.no_z
    y = d["y"].astype(np.int64)
    n_classes = len(d["label_names"])
    names = [str(s) for s in d["label_names"]]
    n_frames = d["n_frames"].astype(int)
    lengths = d["frame_mask"].sum(1).astype(np.int64)
    folds_all = sorted(int(f) for f in np.unique(d["fold"]))
    folds = args.folds if args.folds is not None and len(args.folds) else folds_all

    X_hp, valid_hp = extract_hands_pose(
        d,
        use_z=use_z,
        add_velocity=args.add_velocity,
        add_hand_local=args.add_hand_local,
        add_hand_angles=args.add_hand_angles,
    )
    X_l, valid_l = extract_lips(d, args.meta, lips_mode=args.lips_mode, use_z=use_z)
    X_all = np.concatenate([X_hp, X_l], axis=-1)
    valid_all = np.concatenate([valid_hp, valid_l], axis=-1)

    # Tentukan slice kolom koordinat 3D (x,y,z) yang dirotasi saat --rot-aug-deg > 0
    rot_slices: list[tuple[int, int]] = []
    if use_z:
        base_dim = len(HP_POINTS) * 3  # 147
        rot_slices.append((0, base_dim))
        cur = base_dim
        if args.add_hand_local:
            rot_slices.append((cur, cur + 120))
            cur += 120
        if args.add_hand_angles:
            cur += 68  # invarian rotasi 3D -> tidak perlu dirotasi
        if args.add_velocity:
            rot_slices.append((cur, cur + base_dim))
            cur += base_dim

    hp_dim = X_hp.shape[-1]
    lips_dim = X_l.shape[-1]
    run_name = args.run_name or (
        f"mm_hpl_{args.lips_mode}_{args.fusion}"
        f"{'_vel' if args.add_velocity else ''}"
        f"{'_ang' if args.add_hand_angles else ''}"
        f"_{'mean' if args.no_attention else 'att'}_s{args.seed}"
    )

    print(
        f"Run: {run_name} | data {X_all.shape[0]} video | fitur: hands+pose={hp_dim}, lips({args.lips_mode})={lips_dim} "
        f"(total={X_all.shape[-1]}) | fusion={args.fusion} | attn={not args.no_attention} "
        f"| hand_angles={args.add_hand_angles} | rot_aug={args.rot_aug_deg}deg | fold={folds}"
    )

    if args.check_data:
        for f in folds:
            tr, va, te, Xs, miss, _, _ = prepare_fold(d, X_all, valid_all, f, args.seed, n_classes)
            pad_ok = bool((Xs[~d["frame_mask"].astype(bool)] == 0).all())
            miss_ok = bool((Xs[~valid_all] == 0).all())
            print(
                f"fold {f}: train {len(tr)} | val {len(va)} | test {len(te)} "
                f"| padding nol: {pad_ok} | titik hilang nol: {miss_ok}"
                + (f" | kelas hilang: {[names[c] for c in miss]}" if miss else "")
            )
        print("Cek data selesai.")
        return

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    out = args.out_dir / run_name
    (out / "models").mkdir(parents=True, exist_ok=True)
    if args.save_attention:
        (out / "attention").mkdir(exist_ok=True)
    if args.save_gates:
        (out / "gates").mkdir(exist_ok=True)

    cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    cfg.update(hp_dim=hp_dim, lips_dim=lips_dim, total_dim=int(X_all.shape[-1]))
    (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    print(f"Device: {device}")
    pred_rows, fold_rows = [], []
    history_rows = [] if args.save_history else None
    t0 = time.time()

    for f in folds:
        set_seed(args.seed + f)
        tr, va, te, Xs, miss, mean_arr, std_arr = prepare_fold(d, X_all, valid_all, f, args.seed, n_classes)
        print(f"\n=== Fold {f} | train {len(tr)} | val {len(va)} | test {len(te)} ===")
        if miss:
            print(f"  PERINGATAN: kelas tidak ada di train/val: {[names[c] for c in miss]}")

        model, tprob, talpha, tgate, best = train_fold(
            args, Xs.astype(np.float32), hp_dim, lips_dim, lengths, y, tr, va, te, n_classes, device, print,
            fold_id=f, history_rows=history_rows,
            valid_all=valid_all, mean_arr=mean_arr, std_arr=std_arr, rot_slices=rot_slices,
        )
        tpred = tprob.argmax(1)
        torch.save(model.state_dict(), out / "models" / f"fold{f}.pt")
        if args.save_attention:
            np.save(out / "attention" / f"attn_fold{f}.npy", talpha)
        if args.save_gates and tgate is not None:
            np.save(out / "gates" / f"gate_fold{f}.npy", tgate)

        for sname, m in subset_masks(n_frames[te]).items():
            r = calc_metrics(y[te][m], tpred[m])
            fold_rows.append({"fold": f, "subset": sname, **r, "best_epoch": best["epoch"], "val_f1": best["f1"]})

        s = next(r for r in fold_rows[::-1] if r["fold"] == f and r["subset"] == "semua")
        print(f"  TEST fold {f}: acc {s['acc']:.4f} | macro-F1 {s['macro_f1']:.4f} (epoch terbaik {best['epoch']})")

        for k, i in enumerate(te):
            pred_rows.append(
                {
                    "file": str(d["files"][i]),
                    "y_true": int(y[i]),
                    "y_pred": int(tpred[k]),
                    "conf": float(tprob[k].max()),
                    "n_frames": int(n_frames[i]),
                    "subject": int(d["subject"][i]),
                    "fold": int(f),
                }
            )
        print(f"  waktu berjalan: {(time.time() - t0) / 60:.1f} menit")

    # ---- agregasi ----------------------------------------------------------
    pr = pd.DataFrame(pred_rows)
    fm_df = pd.DataFrame(fold_rows)
    pr.to_csv(out / "predictions.csv", index=False)
    fm_df.to_csv(out / "fold_metrics.csv", index=False)
    if args.save_history and history_rows:
        pd.DataFrame(history_rows).to_csv(out / "history.csv", index=False)

    summary = {"run": run_name, "folds": folds}
    print("\n================ RINGKASAN ================")
    for sname in ["semua", "N<30", "N>=30"]:
        g = fm_df[(fm_df.subset == sname) & (fm_df.n > 0)]
        m = subset_masks(pr["n_frames"].to_numpy())[sname]
        pooled = calc_metrics(pr.y_true[m].to_numpy(), pr.y_pred[m].to_numpy())
        summary[sname] = {
            "pooled": pooled,
            "acc_mean": float(g.acc.mean()),
            "acc_sd": float(g.acc.std(ddof=1)) if len(g) > 1 else None,
            "f1_mean": float(g.macro_f1.mean()),
            "f1_sd": float(g.macro_f1.std(ddof=1)) if len(g) > 1 else None,
        }
        sd_a = f"{g.acc.std(ddof=1):.4f}" if len(g) > 1 else "n/a"
        sd_f = f"{g.macro_f1.std(ddof=1):.4f}" if len(g) > 1 else "n/a"
        print(
            f"{sname:<6} (n={pooled['n']:>4}) | acc {g.acc.mean():.4f} ± {sd_a} "
            f"| macro-F1 {g.macro_f1.mean():.4f} ± {sd_f} "
            f"| gabungan acc {pooled['acc']:.4f} F1 {pooled['macro_f1']:.4f}"
        )
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    yt, yp = pr.y_true.to_numpy(), pr.y_pred.to_numpy()
    cm = confusion_matrix(yt, yp, labels=list(range(n_classes)))
    pd.DataFrame(cm, index=names, columns=names).to_csv(out / "confusion_matrix.csv")

    short = pr.n_frames.to_numpy() < 30
    rows = []
    for c in range(n_classes):
        mc = yt == c
        rows.append(
            {
                "kelas": names[c],
                "n": int(mc.sum()),
                "recall": float((yp[mc] == c).mean()) if mc.any() else np.nan,
                "f1": float(f1_score(yt == c, yp == c, zero_division=0)),
                "n_short": int((mc & short).sum()),
                "recall_short": float((yp[mc & short] == c).mean()) if (mc & short).any() else np.nan,
                "recall_long": float((yp[mc & ~short] == c).mean()) if (mc & ~short).any() else np.nan,
            }
        )
    pc = pd.DataFrame(rows).round(4)
    pc.to_csv(out / "per_class.csv", index=False)
    print("\nKelas dengan recall terendah:")
    print(pc.sort_values("recall").head(8).to_string(index=False))
    print(f"\nHasil tersimpan di: {out}")


if __name__ == "__main__":
    main()
