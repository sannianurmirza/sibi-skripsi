import numpy as np, pandas as pd
d = np.load("features/features_norm.npz", allow_pickle=True)
fm = d["frame_mask"].astype(bool); y = d["y"]; names = d["label_names"]
raw = d["component_mask_raw"]; ip = d["interp_mask"]

rows = []
for k, lb in enumerate(names):
    m = fm[y == k]
    r, i = raw[y == k], ip[y == k]
    rows.append({"kelas": lb,
                 "kiri_asli": r[..., 0][m].mean(), "kiri_diisi": i[..., 0][m].mean(),
                 "kanan_asli": r[..., 1][m].mean(), "kanan_diisi": i[..., 1][m].mean()})
t = pd.DataFrame(rows)
t["rasio_kiri"] = t.kiri_diisi / t.kiri_asli.clip(lower=1e-6)
print(t.round(3).sort_values("rasio_kiri", ascending=False).to_string(index=False))
