"""
Preprocessing fitur bibir geometris dan dinamik untuk menggantikan fitur mentah bibir.
Input: features/features_norm.npz
Output: features/features_lips_geo.npz
"""
import json
import numpy as np
from pathlib import Path
import argparse

BASE = Path(r"C:\Users\PENS\Documents\nia\skripshy")
DEFAULT_IN = BASE / "features" / "features_norm.npz"
DEFAULT_OUT = BASE / "features" / "features_lips_geo.npz"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_IN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    d = np.load(args.input, allow_pickle=True)
    X = d['X_norm'].reshape(-1, 30, 115, 3)
    fm = d['frame_mask'].astype(bool)
    det_lips = d['det_mask'][:, :, 3].astype(bool) & fm
    
    # Metadata untuk indeks bibir
    meta = json.load(open(BASE / "features" / "meta.json"))
    idx_map = {lm: i for i, lm in enumerate(meta['lips_indices'])}
    
    lips = X[:, :, 75:115, :] # (N, 30, 40, 3)
    def get(lm): return lips[:, :, idx_map[lm], :2]
    
    # Geometric features
    w_out = np.linalg.norm(get(291) - get(61), axis=-1).clip(min=1e-4)
    mar_in = np.linalg.norm(get(14) - get(13), axis=-1) / w_out
    mar_out = np.linalg.norm(get(17) - get(0), axis=-1) / w_out
    mar_l = np.linalg.norm(get(87) - get(82), axis=-1) / w_out
    mar_r = np.linalg.norm(get(317) - get(312), axis=-1) / w_out
    w_in = np.linalg.norm(get(308) - get(78), axis=-1) / w_out
    
    geo = np.stack([mar_in, mar_out, mar_l, mar_r, w_in], axis=-1) # (N, 30, 5)
    
    # Per-video temporal centering & velocity
    geo_dyn = np.zeros_like(geo)
    geo_vel = np.zeros_like(geo)
    for i in range(len(X)):
        m = det_lips[i]
        if m.any():
            geo_dyn[i, m] = geo[i, m] - geo[i, m].mean(axis=0, keepdims=True)
            g = geo[i, m]
            v = np.zeros_like(g)
            v[1:] = g[1:] - g[:-1]
            geo_vel[i, m] = v
            
    lips_geo = np.concatenate([geo, geo_dyn, geo_vel], axis=-1) # (N, 30, 15)
    
    # Hands + Pose (original, indices 0-75)
    hands_pose = X[:, :, :75, :].reshape(-1, 30, 75*3)
    
    # Gabung: HandsPose(225) + LipsGeo(15) = 240
    X_new = np.concatenate([hands_pose, lips_geo.reshape(-1, 30, 15)], axis=-1)
    
    # Simpan
    out = {k: d[k] for k in d.files if k != 'X_norm'}
    out['X_norm'] = X_new.astype(np.float32)
    np.savez_compressed(args.output, **out)
    print(f"Tersimpan: {args.output} | Bentuk fitur: {X_new.shape}")

if __name__ == "__main__":
    main()
