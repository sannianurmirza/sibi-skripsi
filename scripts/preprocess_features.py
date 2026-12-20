"""
Preprocessing fitur setelah ekstraksi MediaPipe (features_345.npz -> features_norm.npz).

Tahap yang dikerjakan CLI (satu kali, tidak bergantung fold):
  1. Interpolasi celah pendek per komponen (default <= 3 frame, hanya di tengah gerakan,
     kedua ujung celah harus terdeteksi). Celah di tepi klip atau lebih panjang tetap 0.
     Frame hasil interpolasi ditandai di interp_mask; component_mask asli tidak diubah.
  2. Normalisasi spasial: x,y dikurangi titik tengah bahu lalu dibagi lebar bahu;
     z hanya dibagi lebar bahu (z tiap komponen punya acuan sendiri, jadi tidak dipusatkan).
     Titik yang tidak terdeteksi dan padding tetap 0.

Fungsi pustaka (dipakai saat training, per fold):
  load_norm(path)                          -> dict
  select_features(d, variant, use_z)       -> (Xsel (N,30,F), valid (N,30,F) bool)
  standardize(Xsel, valid, train_mask)     -> (Xs, mean, std)   statistik hanya dari train fold,
                                                                 titik valid saja; hasil dikali mask

Varian fitur (variant):
  hands            : tangan kiri + kanan                         (42 titik)
  hands_pose       : + pose tubuh atas (hidung, bahu, siku, pergelangan)  (49 titik)
  hands_pose_lips  : + 40 titik bibir                            (89 titik)
  full             : seluruh 115 titik (termasuk 33 pose)        (115 titik)
Jumlah fitur = titik x 3 (use_z=True) atau titik x 2 (use_z=False).

Contoh:
  python preprocess_features.py
  python preprocess_features.py --max-gap 3 --input features/features_345.npz
  python preprocess_features.py --selftest

Contoh pemakaian saat training:
  from preprocess_features import load_norm, select_features, standardize
  d = load_norm("features/features_norm.npz")
  Xsel, valid = select_features(d, "hands_pose_lips", use_z=True)
  tr = d["fold"] != 0                      # fold 0 = test
  Xs, mean, std = standardize(Xsel, valid, tr)
  # opsional: kanal mask deteksi -> d["det_mask"] (N,30,4) ditempel ke Xs
  # frame_mask untuk BiLSTM/attention -> d["frame_mask"]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

BASE = Path(r"C:\Users\PENS\Documents\nia\skripshy")
DEFAULT_IN = BASE / "features" / "features_345.npz"
DEFAULT_OUT = BASE / "features" / "features_norm.npz"

T = 30
N_POINTS = 115
N_FEAT = N_POINTS * 3
# komponen: 0 tangan kiri, 1 tangan kanan, 2 pose, 3 bibir
COMP_SLICES = [(0, 63), (63, 126), (126, 225), (225, 345)]
POINT_COMP = np.array([0] * 21 + [1] * 21 + [2] * 33 + [3] * 40)
POSE_UPPER = [0, 11, 12, 13, 14, 15, 16]  # hidung, bahu kiri/kanan, siku, pergelangan
L_SHOULDER, R_SHOULDER = 11, 12
POSE_OFFSET = 42  # indeks titik pose pertama di 115 titik

VARIANTS = {
    "hands": list(range(0, 42)),
    "hands_pose": list(range(0, 42)) + [POSE_OFFSET + i for i in POSE_UPPER],
    "hands_pose_lips": list(range(0, 42)) + [POSE_OFFSET + i for i in POSE_UPPER] + list(range(75, 115)),
    "full": list(range(0, 115)),
}


# ----------------------------------------------------------------------------
def interpolate_short_gaps(X: np.ndarray, comp: np.ndarray, fm: np.ndarray, max_gap: int = 3):
    """Interpolasi linear celah <= max_gap frame di tengah klip, per komponen.

    X: (N,30,345), comp: (N,30,4) deteksi asli, fm: (N,30) frame asli (1) / padding (0).
    Return (X_baru, interp_mask (N,30,4) uint8).
    """
    Xo = X.copy()
    interp = np.zeros(comp.shape, dtype=np.uint8)
    for n in range(X.shape[0]):
        L = int(fm[n].sum())
        if L == 0 or not fm[n, :L].all():
            raise ValueError(f"Video {n}: frame_mask harus berupa frame valid di awal (post-padding)")
        for c, (a, b) in enumerate(COMP_SLICES):
            v = comp[n, :L, c].astype(bool)
            t = 0
            while t < L:
                if v[t]:
                    t += 1
                    continue
                s = t
                while t < L and not v[t]:
                    t += 1
                e = t  # celah = [s, e)
                glen = e - s
                if s > 0 and e < L and glen <= max_gap:
                    left, right = Xo[n, s - 1, a:b], Xo[n, e, a:b]
                    for k in range(glen):
                        w = (k + 1) / (glen + 1)
                        Xo[n, s + k, a:b] = (1 - w) * left + w * right
                    interp[n, s:e, c] = 1
    return Xo, interp


def spatial_normalize(X: np.ndarray, det: np.ndarray, fm: np.ndarray, eps: float = 1e-4):
    """Normalisasi relatif bahu. det: (N,30,4) deteksi efektif (asli + interpolasi).

    Return (X_norm (N,30,345), det_out (N,30,4) uint8, n_frame_gagal).
    Frame tanpa bahu valid dinolkan seluruhnya dan det-nya 0.
    """
    N = X.shape[0]
    P = X.reshape(N, T, N_POINTS, 3)
    ls = P[:, :, POSE_OFFSET + L_SHOULDER]
    rs = P[:, :, POSE_OFFSET + R_SHOULDER]
    center = (ls + rs) / 2
    scale = np.linalg.norm((ls - rs)[..., :2], axis=-1)

    fmb = fm.astype(bool)
    ok = (det[..., 2] == 1) & fmb & (scale > eps)
    failed = int((fmb & ~ok).sum())

    scale_s = np.where(ok, scale, 1.0)
    Xn = P.copy()
    Xn[..., 0:2] = (Xn[..., 0:2] - center[:, :, None, :2]) / scale_s[:, :, None, None]
    Xn[..., 2] = Xn[..., 2] / scale_s[:, :, None]

    pt_det = det[:, :, POINT_COMP].astype(bool) & ok[:, :, None]  # (N,30,115)
    Xn = Xn * pt_det[..., None]
    det_out = (det.astype(bool) & ok[:, :, None]).astype(np.uint8)
    return Xn.reshape(N, T, N_FEAT).astype(np.float32), det_out, failed


# ----------------------------------------------------------------------------
def load_norm(path: str | Path) -> dict:
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files}


def select_features(d: dict, variant: str = "hands_pose_lips", use_z: bool = True):
    """Pilih fitur dari X_norm. Return (Xsel (N,30,F), valid (N,30,F) bool)."""
    if variant not in VARIANTS:
        raise ValueError(f"variant harus salah satu dari {list(VARIANTS)}")
    pts = VARIANTS[variant]
    N = d["X_norm"].shape[0]
    P = d["X_norm"].reshape(N, T, N_POINTS, 3)[:, :, pts]
    if not use_z:
        P = P[..., :2]
    fmb = d["frame_mask"].astype(bool)
    det_pt = d["det_mask"][:, :, POINT_COMP[pts]].astype(bool) & fmb[:, :, None]  # (N,30,P)
    valid = np.repeat(det_pt[..., None], P.shape[-1], axis=-1)
    return P.reshape(N, T, -1).astype(np.float32), valid.reshape(N, T, -1)


def standardize(Xsel: np.ndarray, valid: np.ndarray, train_mask: np.ndarray, eps: float = 1e-6):
    """Z-score per fitur; mean/std hanya dari sampel train dan titik valid. Padding/hilang tetap 0."""
    Xt, Vt = Xsel[train_mask], valid[train_mask]
    cnt = Vt.sum(axis=(0, 1)).clip(min=1)
    mean = (Xt * Vt).sum(axis=(0, 1)) / cnt
    var = (((Xt - mean) ** 2) * Vt).sum(axis=(0, 1)) / cnt
    std = np.sqrt(var)
    std[std < eps] = 1.0
    Xs = ((Xsel - mean) / std) * valid
    return Xs.astype(np.float32), mean.astype(np.float32), std.astype(np.float32)


# ----------------------------------------------------------------------------
def run(args) -> None:
    d = np.load(args.input, allow_pickle=True)
    X, fm, comp = d["X"], d["frame_mask"], d["component_mask"]
    N = X.shape[0]
    print(f"Memuat {args.input} | X={X.shape}")

    Xi, interp = interpolate_short_gaps(X, comp, fm, args.max_gap)
    det = np.maximum(comp, interp)
    Xn, det_out, failed = spatial_normalize(Xi, det, fm)

    fmb = fm.astype(bool)
    print(f"\nInterpolasi (celah <= {args.max_gap} frame):")
    for c, name in enumerate(["tangan_kiri", "tangan_kanan", "pose", "bibir"]):
        before = comp[..., c][fmb].mean()
        after = det[..., c][fmb].mean()
        print(f"  {name:<13}: deteksi {before:.1%} -> {after:.1%}  ({int(interp[..., c].sum())} frame diisi)")
    print(f"Frame gagal dinormalisasi (bahu tidak valid): {failed}")

    out = {k: d[k] for k in d.files if k not in ("X", "component_mask")}
    out.update(X_norm=Xn, det_mask=det_out, interp_mask=interp, component_mask_raw=comp)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **out)

    meta = {"max_gap": args.max_gap, "input": str(args.input), "variants": {k: len(v) for k, v in VARIANTS.items()},
            "normalisasi": "xy: (v - tengah_bahu)/lebar_bahu; z: v/lebar_bahu; titik tak terdeteksi = 0"}
    args.output.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nTersimpan: {args.output}")

    print("\nUkuran fitur per varian:")
    for v, pts in VARIANTS.items():
        print(f"  {v:<16}: {len(pts)} titik -> {len(pts) * 3} fitur (xyz) / {len(pts) * 2} (xy)")


# ----------------------------------------------------------------------------
def selftest() -> None:
    """Uji sintetis: interpolasi, normalisasi, standardisasi."""
    rng = np.random.default_rng(0)
    N = 2
    X = np.zeros((N, T, N_FEAT), np.float32)
    comp = np.zeros((N, T, 4), np.uint8)
    fm = np.zeros((N, T), np.uint8)
    L = [12, 30]
    P = X.reshape(N, T, N_POINTS, 3)
    for n in range(N):
        fm[n, :L[n]] = 1
        comp[n, :L[n]] = 1
        P[n, :L[n]] = rng.random((L[n], N_POINTS, 3))
        P[n, :L[n], POSE_OFFSET + 11, :2] = [0.4, 0.5]
        P[n, :L[n], POSE_OFFSET + 12, :2] = [0.6, 0.5]
    # tangan kanan (komponen 1): celah 2 frame di tengah (3,4), celah di awal (0), celah 4 frame (6..9)
    gaps = [3, 4, 0, 6, 7, 8, 9]
    for t in gaps:
        comp[0, t, 1] = 0
        P[0, t, 21:42] = 0
    # frame akhir video 0 (indeks 11) hilang: celah di tepi, tidak boleh diisi
    comp[0, 11, 1] = 0
    P[0, 11, 21:42] = 0
    X = P.reshape(N, T, N_FEAT)

    Xi, interp = interpolate_short_gaps(X, comp, fm, 3)
    assert interp[0, [3, 4], 1].all(), "celah 2 frame di tengah harus terisi"
    assert not interp[0, 0, 1], "celah di awal tidak boleh terisi"
    assert not interp[0, 6:10, 1].any(), "celah 4 frame tidak boleh terisi"
    assert not interp[0, 11, 1], "celah di tepi akhir tidak boleh terisi"
    Pi = Xi.reshape(N, T, N_POINTS, 3)
    expect = (2 / 3) * Pi[0, 2, 21:42] + (1 / 3) * Pi[0, 5, 21:42]
    assert np.allclose(Pi[0, 3, 21:42], expect, atol=1e-6), "nilai interpolasi linear salah"

    det = np.maximum(comp, interp)
    Xn, det_out, failed = spatial_normalize(Xi, det, fm)
    assert failed == 0
    Pn = Xn.reshape(N, T, N_POINTS, 3)
    # titik di (0.7,0.5,z=0.1) -> (1.0, 0.0, 0.5) (tengah bahu 0.5, lebar 0.2)
    Xt = Xi.copy().reshape(N, T, N_POINTS, 3)
    Xt[1, 5, 0] = [0.7, 0.5, 0.1]
    Xn2, _, _ = spatial_normalize(Xt.reshape(N, T, N_FEAT), det, fm)
    assert np.allclose(Xn2.reshape(N, T, N_POINTS, 3)[1, 5, 0], [1.0, 0.0, 0.5], atol=1e-5), "normalisasi salah"
    assert (Pn[0, 12:] == 0).all(), "padding harus 0"
    assert (Pn[0, 0, 21:42] == 0).all(), "titik tak terdeteksi harus 0"

    d = {"X_norm": Xn, "det_mask": det_out, "frame_mask": fm}
    for var, npts in [("hands", 42), ("hands_pose", 49), ("hands_pose_lips", 89), ("full", 115)]:
        Xs, v = select_features(d, var, True)
        assert Xs.shape == (N, T, npts * 3), (var, Xs.shape)
        Xs2, _ = select_features(d, var, False)
        assert Xs2.shape == (N, T, npts * 2)
    Xsel, valid = select_features(d, "hands_pose_lips", True)
    Xs, mean, std = standardize(Xsel, valid, np.array([True, False]))
    assert (Xs[0, 12:] == 0).all(), "padding harus tetap 0 setelah standardisasi"
    assert (Xs[~valid] == 0).all()
    m = valid[0].any(axis=0)
    assert abs(Xs[0][valid[0]].mean()) < 0.5
    print("SELFTEST OK (interpolasi, normalisasi, pemilihan varian, standardisasi)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Preprocessing fitur: interpolasi + normalisasi spasial.")
    ap.add_argument("--input", type=Path, default=DEFAULT_IN)
    ap.add_argument("--output", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--max-gap", type=int, default=3, help="Celah maksimum (frame) yang diinterpolasi.")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    run(a)


if __name__ == "__main__":
    main()
