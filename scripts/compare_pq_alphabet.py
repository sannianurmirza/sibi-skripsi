"""
Ablation 2x2 Alphabet (seed 2024):
  1. Baseline               : D01_alphabet_m11_dup_s2024
  2. Solusi 1 (Hand Angles) : D01_alphabet_ang_s2024
  3. Solusi 2 (Rot Aug 15)  : D01_alphabet_rot15_s2024
  4. Gabungan 1 + 2         : D01_alphabet_ang_rot15_s2024

Menampilkan: Acc, Macro-F1, Short/Long Acc, p/q F1 & Recall, p->q, q->p,
total error p<->q, serta uji McNemar exact vs Baseline (semua sampel & khusus p/q).

Contoh:
  .\.venv\Scripts\python.exe scripts/compare_pq_alphabet.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

BASE = Path(r"C:\Users\PENS\Documents\nia\skripshy")
RES = BASE / "results_alphabet"

DEFAULT_RUNS = [
    "D01_alphabet_m11_dup_s2024",
    "D01_alphabet_ang_s2024",
    "D01_alphabet_rot15_s2024",
    "D01_alphabet_ang_rot15_s2024",
]


def mcnemar_p(ok_new: np.ndarray, ok_base: np.ndarray) -> float:
    b = int((ok_new & ~ok_base).sum())
    c = int((~ok_new & ok_base).sum())
    if b + c == 0:
        return 1.0
    return float(stats.binomtest(min(b, c), b + c, 0.5, alternative="two-sided").pvalue)


def load_run(run_name: str) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    rdir = RES / run_name
    pr = pd.read_csv(rdir / "predictions.csv").sort_values("file").reset_index(drop=True)
    pc = pd.read_csv(rdir / "per_class.csv").set_index("kelas")
    labels = pc.index.astype(str).tolist()
    return pr, pc, labels


def main() -> None:
    runs = sys.argv[1:] if len(sys.argv) > 1 else DEFAULT_RUNS
    loaded = {}
    for rn in runs:
        if (RES / rn / "predictions.csv").exists():
            loaded[rn] = load_run(rn)
        else:
            print(f"[SKIP] Belum ada hasil: {RES / rn}")
    if not loaded:
        return

    base_name = runs[0] if runs[0] in loaded else next(iter(loaded))
    base_pr, _, base_labels = loaded[base_name]
    base_ok = (base_pr["y_true"] == base_pr["y_pred"]).to_numpy()
    ip, iq = base_labels.index("p"), base_labels.index("q")
    pq_mask = base_pr["y_true"].isin([ip, iq]).to_numpy()

    rows = []
    for rn, (pr, pc, labels) in loaded.items():
        yt, yp = pr["y_true"].to_numpy(), pr["y_pred"].to_numpy()
        ok = yt == yp
        cm = confusion_matrix(yt, yp, labels=list(range(len(labels))))
        p2q, q2p = int(cm[ip, iq]), int(cm[iq, ip])
        short = pr["n_frames"].to_numpy() < 30
        acc = accuracy_score(yt, yp) * 100.0
        base_acc = base_ok.mean() * 100.0
        rows.append({
            "run": rn,
            "acc": acc,
            "d_acc": acc - base_acc,
            "f1": f1_score(yt, yp, average="macro") * 100.0,
            "short": accuracy_score(yt[short], yp[short]) * 100.0,
            "long": accuracy_score(yt[~short], yp[~short]) * 100.0,
            "p_f1": float(pc.loc["p", "f1"]) * 100.0,
            "q_f1": float(pc.loc["q", "f1"]) * 100.0,
            "p->q": p2q,
            "q->p": q2p,
            "pq_err": p2q + q2p,
            "tot_err": int((~ok).sum()),
            "mc_p_all": 1.0 if rn == base_name else mcnemar_p(ok, base_ok),
            "mc_p_pq": 1.0 if rn == base_name else mcnemar_p(ok[pq_mask], base_ok[pq_mask]),
        })

    df = pd.DataFrame(rows)
    print("\n=== ABLATION 2x2 ALPHABET (HAND ANGLES 3D & ROTATION AUG 3D, SEED 2024) ===")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}" if x < 1.0 and x > 0 else f"{x:.2f}"))


if __name__ == "__main__":
    main()
