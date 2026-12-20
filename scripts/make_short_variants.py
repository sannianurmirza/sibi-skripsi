"""
Buat varian penanganan video pendek (N < 30) dari features_norm.npz, tanpa ekstraksi ulang.

Varian (Evaluasi 7), selain `pad` (zero post-padding) yang sudah ada:
  dup    : duplikasi merata. 30 timestep diambil dari L frame asli dengan indeks round(linspace(0, L-1, 30)).
           Setara baseline Ho & Santoso, tetapi tracking MediaPipe tetap utuh karena ekstraksi sudah memakai semua frame.
  interp : interpolasi linear fitur antar frame asli. Komponen hanya dianggap terdeteksi jika kedua frame
           tetangga terdeteksi; titik yang tidak valid dinolkan.

Video N >= 30 tidak diubah. Untuk video yang diperpanjang, frame_mask menjadi 1 untuk seluruh 30 timestep,
sedangkan n_frames tetap panjang ASLI sehingga laporan subset N<30 tetap benar.
Velocity dan fitur lain dihitung oleh skrip training SESUDAH langkah ini.

Contoh:
  python scripts/make_short_variants.py
  python scripts/make_short_variants.py --modes dup
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from preprocess_features import N_POINTS, POINT_COMP, T

BASE = Path(r"C:\Users\PENS\Documents\nia\skripshy")
DEFAULT_IN = BASE / "features" / "features_norm.npz"


def resample_dup(d: dict, n: int, L: int) -> None:
    idx = np.round(np.linspace(0, L - 1, T)).astype(int)
    for key in ("X_norm", "det_mask", "interp_mask", "component_mask_raw", "pose_visibility"):
        if key in d:
            d[key][n] = d[key][n][idx]
    d["frame_mask"][n] = 1


def resample_interp(d: dict, n: int, L: int) -> None:
    u = np.linspace(0, L - 1, T)
    i0 = np.clip(np.floor(u).astype(int), 0, L - 2)
    a = (u - i0).astype(np.float32)
    X = d["X_norm"][n].reshape(T, N_POINTS, 3)
    Xi = (1 - a)[:, None, None] * X[i0] + a[:, None, None] * X[np.minimum(i0 + 1, L - 1)]
    det = d["det_mask"][n].astype(bool)
    det_out = np.where((a == 0)[:, None], det[i0], det[i0] & det[np.minimum(i0 + 1, L - 1)])
    pt = det_out[:, POINT_COMP]  # (T, 115)
    Xi = Xi * pt[..., None]
    d["X_norm"][n] = Xi.reshape(T, -1).astype(np.float32)
    d["det_mask"][n] = det_out.astype(np.uint8)
    nearest = np.clip(np.round(u).astype(int), 0, L - 1)
    for key in ("interp_mask", "component_mask_raw", "pose_visibility"):
        if key in d:
            d[key][n] = d[key][n][nearest]
    d["frame_mask"][n] = 1


def make_variant(src: dict, mode: str) -> tuple[dict, int]:
    d = {k: v.copy() for k, v in src.items()}
    fm = src["frame_mask"]
    changed = 0
    for n in range(fm.shape[0]):
        L = int(fm[n].sum())
        if L >= T:
            continue
        if L < 2:
            raise ValueError(f"Video {n} hanya {L} frame valid")
        (resample_dup if mode == "dup" else resample_interp)(d, n, L)
        changed += 1
    return d, changed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=DEFAULT_IN)
    ap.add_argument("--modes", nargs="+", choices=["dup", "interp"], default=["dup", "interp"])
    ap.add_argument("--out-dir", type=Path, default=None)
    a = ap.parse_args()

    src = {k: v for k, v in np.load(a.input, allow_pickle=True).items()}
    out_dir = a.out_dir or a.input.parent
    n_short = int((src["frame_mask"].sum(1) < T).sum())
    print(f"Video: {src['frame_mask'].shape[0]} | N<30: {n_short} ({n_short / src['frame_mask'].shape[0]:.1%})")

    for mode in a.modes:
        d, changed = make_variant(src, mode)
        out = out_dir / f"{a.input.stem}_{mode}.npz"
        np.savez_compressed(out, **d)
        L_all = d["frame_mask"].sum(1)
        print(f"[{mode}] {changed} video diperpanjang | panjang min/maks setelah: {L_all.min()}/{L_all.max()} -> {out}")


if __name__ == "__main__":
    main()
