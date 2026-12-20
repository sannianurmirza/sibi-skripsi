import numpy as np, pandas as pd
d = np.load("features/features_345.npz", allow_pickle=True)
fm = d["frame_mask"].astype(bool); cm = d["component_mask"].astype(bool)
y = d["y"]; names = d["label_names"]; subj = d["subject"]

def runs(v):
    out, i = [], 0
    while i < len(v):
        if not v[i]:
            j = i
            while j < len(v) and not v[j]:
                j += 1
            out.append((i, j - i)); i = j
        else:
            i += 1
    return out

rows = []
for n in range(len(y)):
    L = int(fm[n].sum())
    for nama, v in [("kanan", cm[n, :L, 1]), ("apa_pun", cm[n, :L, 0] | cm[n, :L, 1])]:
        for s, l in runs(v):
            tipe = "tepi" if (s == 0 or s + l == L) else "dalam"
            rows.append((names[y[n]], nama, tipe, l, L))
g = pd.DataFrame(rows, columns=["kelas", "tangan", "tipe", "panjang", "L"])

for nama in ["kanan", "apa_pun"]:
    s = g[g.tangan == nama]
    print(f"\n[{nama}] frame hilang menurut tipe celah:")
    print(s.groupby("tipe").panjang.sum().div(s.panjang.sum()).round(3).to_string())
    dalam = s[s.tipe == "dalam"].panjang
    print("celah dalam (1 / 2 / 3 / 4-6 / >=7 frame):",
          [int((dalam == 1).sum()), int((dalam == 2).sum()), int((dalam == 3).sum()),
           int(((dalam >= 4) & (dalam <= 6)).sum()), int((dalam >= 7).sum())])

print("\nPer kelas bermasalah, proporsi frame hilang di tepi (apa_pun):")
for k in ["masak", "apa", "selamat", "siang", "kue", "beli"]:
    s = g[(g.tangan == "apa_pun") & (g.kelas == k)]
    print(f"  {k:<9} tepi={s[s.tipe=='tepi'].panjang.sum()} dalam={s[s.tipe=='dalam'].panjang.sum()}")

# apakah ada signer kidal? (rasio kiri/kanan per signer)
r = {int(s): cm[..., 0][fm & (subj[:, None] == s)].mean() / cm[..., 1][fm & (subj[:, None] == s)].mean()
     for s in np.unique(subj)}
print("\nRasio kiri/kanan per signer (tertinggi):", sorted(r.items(), key=lambda x: -x[1])[:3])