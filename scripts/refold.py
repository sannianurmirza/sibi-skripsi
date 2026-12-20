"""
Buat salinan features_norm.npz dengan kolom `fold` yang baru (tanpa ekstraksi ulang).

Dua mode:
  1) Fold baru per signer dengan seed lain (StratifiedGroupKFold, grup = signer)
  2) Leave-one-signer-out (--loso): tiap signer menjadi satu fold test (22 fold)

Berguna untuk menguji apakah hasil bergantung pada pengelompokan signer yang dipakai
selama pengembangan model (Evaluasi 9: ketahanan).

Contoh:
  python scripts/refold.py --seed 7 --max-ari 0.4 --output features/features_norm_refold7.npz
  python scripts/refold.py --loso --output features/features_norm_loso.npz
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import StratifiedGroupKFold

BASE = Path(r"C:\Users\PENS\Documents\nia\skripshy")
DEFAULT_IN = BASE / "features" / "features_norm.npz"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=DEFAULT_IN)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--loso", action="store_true", help="Leave-one-signer-out (satu signer per fold).")
    ap.add_argument(
        "--max-ari",
        type=float,
        default=None,
        help="Cari otomatis seed (mulai dari --seed, maks 300 percobaan) hingga ARI <= nilai ini, mis. 0.4.",
    )
    a = ap.parse_args()

    d = {k: v for k, v in np.load(a.input, allow_pickle=True).items()}
    y, subject, old = d["y"], d["subject"], d["fold"]
    subs = np.unique(subject)

    if a.loso:
        new = np.array([int(np.where(subs == s)[0][0]) for s in subject])
        print(f"Mode LOSO: {len(subs)} fold (satu signer per fold)")
    else:
        n_classes_ = int(y.max()) + 1
        sig_old_ = np.array([old[subject == s][0] for s in subs])

        def build(seed: int):
            f_arr = np.full(len(y), -1, dtype=int)
            sg = StratifiedGroupKFold(n_splits=a.n_folds, shuffle=True, random_state=seed)
            for f, (_, te) in enumerate(sg.split(np.zeros(len(y)), y, groups=subject)):
                f_arr[te] = f
            ari_ = adjusted_rand_score(sig_old_, np.array([f_arr[subject == s][0] for s in subs]))
            ok_ = all(((f_arr == f) & (y == c)).sum() > 0 for f in range(a.n_folds) for c in range(n_classes_))
            return f_arr, ari_, ok_

        seed = a.seed
        new, ari_, _ = build(seed)
        if a.max_ari is not None:
            best = None
            for s_try in range(a.seed, a.seed + 300):
                f_try, ari_try, ok_try = build(s_try)
                if ok_try and (best is None or ari_try < best[2]):
                    best = (s_try, f_try, ari_try)
                if ok_try and ari_try <= a.max_ari:
                    break
            seed, new, ari_ = best
            note = "" if ari_ <= a.max_ari else f"  PERINGATAN: target ARI <= {a.max_ari} tidak tercapai; dipakai terendah."
            print(f"Seed terpilih otomatis: {seed} (ARI {ari_:.2f}){note}")
        print(f"Mode fold baru: seed={seed}, {a.n_folds} fold")

    assert (new >= 0).all(), "Ada video tanpa fold"
    for s in subs:
        assert len(set(new[subject == s])) == 1, f"Signer {s} terpecah ke beberapa fold"
    n_classes = int(y.max()) + 1
    if not a.loso:
        small = np.array([[((new == f) & (y == c)).sum() for c in range(n_classes)] for f in sorted(set(new))])
        print(f"Video test per kelas per fold: min={small.min()} maks={small.max()}")
        if small.min() == 0:
            print("PERINGATAN: ada kelas yang tidak muncul di test pada suatu fold. Coba seed lain.")

    sig_old = np.array([old[subject == s][0] for s in subs])
    sig_new = np.array([new[subject == s][0] for s in subs])
    ari = adjusted_rand_score(sig_old, sig_new)
    print(f"Kemiripan pengelompokan signer dengan pembagian asli (ARI): {ari:.2f}  (0 = tidak mirip, 1 = identik)")
    if not a.loso and ari > 0.5:
        print("PERINGATAN: pembagian masih mirip dengan yang asli. Coba seed lain agar pengujian lebih berarti.")

    n_short = {}
    for f in sorted(set(new)):
        m = new == f
        n_short[f] = (d["n_frames"][m] < 30).mean()
    print("Ringkasan fold (video, signer, %N<30):")
    for f in sorted(set(new))[:8]:
        m = new == f
        print(f"  fold {f:>2}: {m.sum():>4} video | {len(set(subject[m])):>2} signer | {n_short[f]:.1%}")
    if a.loso:
        print("  ...")

    d["fold_original"] = old
    d["fold"] = new
    a.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.output, **d)
    print(f"\nTersimpan: {a.output}")


if __name__ == "__main__":
    main()
