import numpy as np, pandas as pd
d = np.load("features/features_345.npz", allow_pickle=True)
fm = d["frame_mask"].astype(bool); cm = d["component_mask"]; vis = d["pose_visibility"]
names = d["label_names"]; y = d["y"]; subj = d["subject"]

rows = []
for k, lb in enumerate(names):
    m = fm[y == k]
    c = cm[y == k]
    rows.append({"kelas": lb,
        "kiri": c[..., 0][m].mean(), "kanan": c[..., 1][m].mean(),
        "kedua_hilang": ((c[..., 0] == 0) & (c[..., 1] == 0))[m].mean()})
t = pd.DataFrame(rows).round(3)
print(t.sort_values("kanan").to_string(index=False))

# deteksi tangan kanan per signer
rs = pd.Series({s: cm[..., 1][fm & (subj[:, None] == s)].mean() for s in np.unique(subj)}).round(3)
print("\nTangan kanan per signer (terendah):\n", rs.sort_values().head(5).to_string())

# visibility bahu, siku, pergelangan (indeks 11-16)
print("\nMean visibility pose 11-16:", vis[..., 11:17][fm].mean(axis=0).round(2))