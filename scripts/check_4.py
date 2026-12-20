import numpy as np
from preprocess_features import load_norm
from train_bilstm_attention import split_train_val

d = load_norm(r"C:\Users\PENS\Documents\nia\skripshy\features\features_norm.npz")
y, subject, fold = d["y"], d["subject"], d["fold"]
SEED = 42  # seed model; sama dengan --seed saat training

for f in sorted(set(fold)):
    te = np.where(fold == f)[0]
    rest = np.where(fold != f)[0]
    tr, va = split_train_val(rest, y, subject, SEED + int(f))
    S = lambda idx: sorted(set(subject[idx].tolist()))
    print(f"Fold {f}")
    print("  train:", S(tr))
    print("  val  :", S(va))
    print("  test :", S(te))
    assert not (set(S(tr)) & set(S(va)) or set(S(tr)) & set(S(te)) or set(S(va)) & set(S(te)))
print("Tidak ada signer yang sama di dua himpunan.")