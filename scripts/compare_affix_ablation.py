"""
Ablation 2x2 Affix (seed 999 — best baseline D01_affix_m11_dup_s999):
  1. Baseline               : D01_affix_m11_dup_s999
  2. Solusi 1 (Hand Angles) : D01_affix_ang_s999
  3. Solusi 2 (Rot Aug 15)  : D01_affix_rot15_s999
  4. Gabungan 1 + 2         : D01_affix_ang_rot15_s999

Contoh:
  .\.venv\Scripts\python.exe scripts/compare_affix_ablation.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

BASE = Path(r"C:\Users\PENS\Documents\nia\skripshy")
RES = BASE / "results_affix"

DEFAULT_RUNS = [
    "D01_affix_m11_dup_s999",
    "D01_affix_ang_s999",
    "D01_affix_rot15_s999",
    "D01_affix_ang_rot15_s999",
]

FOCUS_CLASSES = ["ke", "pe", "di", "pun", "man", "se", "me", "ter", "ti", "wati"]
FOCUS_PAIRS = [
    ("di", "ke"),
    ("me", "ter"),
    ("me", "se"),
    ("man", "pun"),
    ("ke", "ter"),
    ("pe", "se"),
    ("ke", "pe"),
    ("di", "pe"),
    ("ti", "wati"),
]


def mcnemar_p(ok_new: np.ndarray, ok_base: np.ndarray) -> float:
    b = int((ok_new & ~ok_base).sum())
    c = int((~ok_new & ok_base).sum())
    if b + c == 0:
        return 1.0
    return float(stats.binomtest(min(b, c), b + c, 0.5, alternative="two-sided").pvalue)


def load_run(run_name: str):
    rdir = RES / run_name
    pr = pd.read_csv(rdir / "predictions.csv").sort_values("file").reset_index(drop=True)
    pc = pd.read_csv(rdir / "per_class.csv").set_index("kelas")
    fm = pd.read_csv(rdir / "fold_metrics.csv")
    fm = fm[fm["subset"] == "semua"].set_index("fold")
    labels = pc.index.astype(str).tolist()
    return pr, pc, fm, labels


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
    base_pr, _, _, base_labels = loaded[base_name]
    base_ok = (base_pr["y_true"] == base_pr["y_pred"]).to_numpy()
    base_acc = base_ok.mean() * 100.0

    g_rows, c_rows, p_rows = [], [], []
    for rn, (pr, pc, fm, labels) in loaded.items():
        yt, yp = pr["y_true"].to_numpy(), pr["y_pred"].to_numpy()
        ok = yt == yp
        short = pr["n_frames"].to_numpy() < 30
        acc = accuracy_score(yt, yp) * 100.0
        g_rows.append({
            "run": rn,
            "acc": acc,
            "d_acc": acc - base_acc,
            "f1": f1_score(yt, yp, average="macro") * 100.0,
            "short": accuracy_score(yt[short], yp[short]) * 100.0,
            "long": accuracy_score(yt[~short], yp[~short]) * 100.0,
            "fold_sd": fm["acc"].std() * 100.0,
            "fold3": fm.loc[3, "acc"] * 100.0,
            "tot_err": int((~ok).sum()),
            "mc_p": 1.0 if rn == base_name else mcnemar_p(ok, base_ok),
        })

        crow = {"run": rn}
        for c in FOCUS_CLASSES:
            crow[c] = float(pc.loc[c, "f1"]) * 100.0
        c_rows.append(crow)

        cm = confusion_matrix(yt, yp, labels=list(range(len(labels))))
        prow = {"run": rn}
        for a, b in FOCUS_PAIRS:
            ia, ib = labels.index(a), labels.index(b)
            prow[f"{a}<->{b}"] = int(cm[ia, ib] + cm[ib, ia])
        p_rows.append(prow)

    print("\n=== 1. ABLATION 2x2 AFFIX (SEED 999) ===")
    print(pd.DataFrame(g_rows).to_string(index=False, float_format=lambda x: f"{x:.4f}" if 0 < x < 1 else f"{x:.2f}"))

    print("\n=== 2. F1 PER KELAS FOKUS (%) ===")
    print(pd.DataFrame(c_rows).to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    print("\n=== 3. PASANGAN KONFUSI FOKUS (JUMLAH ERROR) ===")
    print(pd.DataFrame(p_rows).to_string(index=False))


if __name__ == "__main__":
    main()
