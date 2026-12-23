r"""
Eksperimen Terarah Peningkatan Akurasi Affix SIBI (18 Kelas Imbuhan)
Berbasis 4 Hipotesis dari Analisis Statistik 5-Seed:

  - H1 (temporal) : features_norm_interp.npz — menghilangkan frame duplikat statis (vel=0)
                    di zona 20-29 frame.
  - H2 (bibir)    : --lips-mode local_dyn --lips-hidden 48 (48 fitur kontur bibir dinamis) —
                    langsung menarget pasangan dengan aktivasi gate bibir tertinggi
                    (ti<->wati, man<->pun, kah<->kan).
  - H3 (lokal)    : --use-conv (residual Conv1D k=3 sebelum BiLSTM) — menangkap pola transisi
                    jari lokal pada klaster awalan (di/ke/ter/me/se/pe).
  - H4 (reg_aug)  : augmentasi spasial-temporal (noise, scale jitter, time warp) & regularisasi
                    lebih kuat untuk menekan gap Train-Test (13,7 pp) dan domain shift Fold 3.

Metodologi:
  - Semua 8 run memakai seed=2024 (apple-to-apple dengan baseline D01_affix_m11_dup_s2024 = 86,42%).
  - Output terisolasi di results_affix/eksperimen_peningkatan/ (tidak menimpa hasil 5-seed lama).
  - Peringkat resmi memakai VAL Macro-F1 (bebas kebocoran test); kandidat terbaik nantinya
    divalidasi penuh pada 5-seed (7, 42, 123, 999, 2024).
  - Otomatis resume & tahan terhadap exit code teardown CUDA Windows.
  - Otomatis melaporkan diagnostik spesifik: Fold 3 Acc, Gap Train-Test, F1 (ti, wati, ke, me, ter),
    serta jumlah error pasangan ti<->wati.

Contoh perintah:
  .\.venv\Scripts\python.exe scripts/run_affix_experiments.py --dry-run
  .\.venv\Scripts\python.exe scripts/run_affix_experiments.py
  .\.venv\Scripts\python.exe scripts/run_affix_experiments.py --groups bibir reg_aug
  .\.venv\Scripts\python.exe scripts/run_affix_experiments.py --summary-only
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

BASE = Path(r"C:\Users\PENS\Documents\nia\skripshy")
FEAT_DIR = BASE / "features_affix"
RES_DIR = BASE / "results_affix"
REF_DIR = RES_DIR / "D01_affix_m11_dup_s2024"
OUT_EXP = RES_DIR / "eksperimen_peningkatan"
MM_SCRIPT = BASE / "scripts" / "train_multimodal_attention.py"
PY = sys.executable

SEED_TETAP = 2024
EST_MENIT_PER_RUN = 3.0

BASE_CFG = {
    "data": str(FEAT_DIR / "features_norm_dup.npz"),
    "meta": str(FEAT_DIR / "meta.json"),
    "lips_mode": "geo",
    "fusion": "gated",
    "no_z": False,
    "add_velocity": True,
    "add_hand_local": True,
    "use_conv": False,
    "time_warp": 0.0,
    "noise_std": 0.0,
    "scale_jitter": 0.0,
    "no_attention": False,
    "epochs": 120,
    "patience": 15,
    "batch_size": 32,
    "lr": 0.001,
    "weight_decay": 0.0001,
    "hidden": 128,
    "lips_hidden": 32,
    "layers": 2,
    "dropout": 0.3,
    "lips_dropout": 0.5,
    "lips_mod_drop": 0.2,
    "label_smoothing": 0.05,
    "class_weight": False,
    "device": "auto",
}

EXPERIMENTS: list[tuple[str, str, str, dict]] = [
    # Ablasi 1 faktor (H1 - H4)
    (
        "AF01_interp",
        "temporal",
        "H1: data=features_norm_interp.npz (smooth N<30)",
        {"data": str(FEAT_DIR / "features_norm_interp.npz")},
    ),
    (
        "AF02_lips_local",
        "bibir",
        "H2: lips_mode=local_dyn (48 fitur), lips_hidden=48",
        {"lips_mode": "local_dyn", "lips_hidden": 48},
    ),
    (
        "AF03_conv1d",
        "lokal",
        "H3: use_conv=True (residual Conv1D k=3)",
        {"use_conv": True},
    ),
    (
        "AF04_aug_signer",
        "reg_aug",
        "H4: noise=0.02, scale=0.06, time_warp=0.15",
        {"noise_std": 0.02, "scale_jitter": 0.06, "time_warp": 0.15},
    ),
    (
        "AF05_reg_strong",
        "reg_aug",
        "H4: drop=0.40, wd=5e-4, ls=0.08, bs=64",
        {"dropout": 0.4, "weight_decay": 0.0005, "label_smoothing": 0.08, "batch_size": 64},
    ),
    # Kombinasi terarah
    (
        "AF06_lips_conv",
        "kombo",
        "H2+H3: local_dyn(48) + Conv1D",
        {"lips_mode": "local_dyn", "lips_hidden": 48, "use_conv": True},
    ),
    (
        "AF07_lips_aug",
        "kombo",
        "H2+H4: local_dyn(48) + aug(noise=0.02,scale=0.06,warp=0.15)",
        {"lips_mode": "local_dyn", "lips_hidden": 48, "noise_std": 0.02, "scale_jitter": 0.06, "time_warp": 0.15},
    ),
    (
        "AF08_full_combo",
        "kombo",
        "H1+H2+H3+H4: interp + local_dyn(48) + Conv1D + aug + reg(0.35,3e-4)",
        {
            "data": str(FEAT_DIR / "features_norm_interp.npz"),
            "lips_mode": "local_dyn",
            "lips_hidden": 48,
            "use_conv": True,
            "noise_std": 0.02,
            "scale_jitter": 0.06,
            "time_warp": 0.15,
            "dropout": 0.35,
            "weight_decay": 0.0003,
        },
    ),
]

ALL_GROUPS = ["temporal", "bibir", "lokal", "reg_aug", "kombo"]


def sudah_selesai(run_dir: Path) -> bool:
    req = ["summary.json", "fold_metrics.csv", "history.csv", "predictions.csv", "per_class.csv"]
    return all((run_dir / f).exists() for f in req)


def bangun_perintah(run_name: str, overrides: dict) -> list[str]:
    cfg = dict(BASE_CFG)
    cfg.update(overrides)
    cmd = [
        PY,
        str(MM_SCRIPT),
        "--data", str(cfg["data"]),
        "--meta", str(cfg["meta"]),
        "--out-dir", str(OUT_EXP),
        "--run-name", run_name,
        "--lips-mode", str(cfg["lips_mode"]),
        "--fusion", str(cfg["fusion"]),
        "--seed", str(SEED_TETAP),
        "--epochs", str(cfg["epochs"]),
        "--patience", str(cfg["patience"]),
        "--batch-size", str(cfg["batch_size"]),
        "--lr", str(cfg["lr"]),
        "--weight-decay", str(cfg["weight_decay"]),
        "--hidden", str(cfg["hidden"]),
        "--lips-hidden", str(cfg["lips_hidden"]),
        "--layers", str(cfg["layers"]),
        "--dropout", str(cfg["dropout"]),
        "--lips-dropout", str(cfg["lips_dropout"]),
        "--lips-mod-drop", str(cfg["lips_mod_drop"]),
        "--label-smoothing", str(cfg["label_smoothing"]),
        "--time-warp", str(cfg["time_warp"]),
        "--noise-std", str(cfg["noise_std"]),
        "--scale-jitter", str(cfg["scale_jitter"]),
        "--device", str(cfg["device"]),
        "--save-history",
        "--save-gates",
    ]
    if cfg.get("no_z"):
        cmd.append("--no-z")
    if cfg.get("add_velocity"):
        cmd.append("--add-velocity")
    if cfg.get("add_hand_local"):
        cmd.append("--add-hand-local")
    if cfg.get("use_conv"):
        cmd.append("--use-conv")
    if cfg.get("no_attention"):
        cmd.append("--no-attention")
    if cfg.get("class_weight"):
        cmd.append("--class-weight")
    return cmd


def baca_baris(run_dir: Path, nama: str, kelompok: str, deskripsi: str) -> dict | None:
    if not sudah_selesai(run_dir):
        return None
    summ = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    fm = pd.read_csv(run_dir / "fold_metrics.csv")
    fm = fm[fm["subset"] == "semua"].set_index("fold")
    h = pd.read_csv(run_dir / "history.csv")
    pr = pd.read_csv(run_dir / "predictions.csv")
    labels = pd.read_csv(run_dir / "per_class.csv")["kelas"].astype(str).tolist()
    idx_lbl = {lbl: i for i, lbl in enumerate(labels)}

    tr_accs, va_accs, va_f1s, vl_bests = [], [], [], []
    for f in sorted(fm.index):
        g = h[h["fold"] == f].sort_values("epoch")
        is_best = g["is_best"].astype(str).str.lower().isin(["true", "1", "yes"])
        b = g[is_best].iloc[-1] if is_best.any() else g.loc[g["val_f1"].idxmax()]
        tr_accs.append(float(b["train_acc"]) * 100.0 if "train_acc" in g.columns else np.nan)
        va_accs.append(float(b["val_acc"]) * 100.0)
        va_f1s.append(float(b["val_f1"]) * 100.0)
        vl_bests.append(float(b["val_loss"]))

    _, _, f1_arr, _ = precision_recall_fscore_support(
        pr["y_true"], pr["y_pred"], labels=list(range(len(labels))), zero_division=0
    )
    cm = confusion_matrix(pr["y_true"], pr["y_pred"], labels=list(range(len(labels))))
    i_ti, i_wa = idx_lbl["ti"], idx_lbl["wati"]
    err_ti_wa = int(cm[i_ti, i_wa] + cm[i_wa, i_ti])
    hard5_f1 = float(np.mean([f1_arr[idx_lbl[k]] for k in ["ti", "wati", "ke", "me", "ter"]]) * 100.0)

    tr_m = float(np.nanmean(tr_accs))
    te_m = float(summ["semua"]["acc_mean"]) * 100.0

    return {
        "run": nama,
        "kelompok": kelompok,
        "deskripsi": deskripsi,
        "val_f1": float(np.mean(va_f1s)),
        "val_acc": float(np.mean(va_accs)),
        "val_loss": float(np.mean(vl_bests)),
        "test_pooled_acc": float(summ["semua"]["pooled"]["acc"]) * 100.0,
        "test_pooled_f1": float(summ["semua"]["pooled"]["macro_f1"]) * 100.0,
        "test_fold_sd": float(summ["semua"]["acc_sd"]) * 100.0,
        "short_acc": float(summ["N<30"]["pooled"]["acc"]) * 100.0,
        "long_acc": float(summ["N>=30"]["pooled"]["acc"]) * 100.0,
        "fold3_acc": float(fm.loc[3, "acc"]) * 100.0,
        "train_acc": tr_m,
        "gap_train_test": tr_m - te_m,
        "hard5_f1": hard5_f1,
        "err_ti_wati": err_ti_wa,
    }


def buat_ringkasan() -> None:
    OUT_EXP.mkdir(parents=True, exist_ok=True)
    rows = []
    ref_row = baca_baris(REF_DIR, "BASE_D01_dup_s2024", "baseline", "M11 Duplicate baseline (geo, no-conv, no-aug)")
    if ref_row is not None:
        rows.append(ref_row)

    for code, grp, desc, _ in EXPERIMENTS:
        r = baca_baris(OUT_EXP / code, code, grp, desc)
        if r is not None:
            rows.append(r)

    if not rows:
        print("Belum ada hasil eksperimen.")
        return

    df = pd.DataFrame(rows)
    base_acc = float(df.loc[df["run"] == "BASE_D01_dup_s2024", "test_pooled_acc"].iloc[0]) if (df["run"] == "BASE_D01_dup_s2024").any() else 0.0
    df["delta_test_acc"] = df["test_pooled_acc"] - base_acc
    df_sorted = df.sort_values("val_f1", ascending=False).reset_index(drop=True)

    csv_p = OUT_EXP / "RANGKUMAN_EKSPERIMEN_AFFIX.csv"
    df_sorted.round(4).to_csv(csv_p, index=False)

    print("\n" + "=" * 116)
    print("RANGKUMAN EKSPERIMEN PENINGKATAN AFFIX (Diurutkan berdasarkan VAL Macro-F1, Seed=2024)")
    print("=" * 116)
    cols = [
        "run", "kelompok", "val_f1", "test_pooled_acc", "delta_test_acc",
        "short_acc", "fold3_acc", "gap_train_test", "hard5_f1", "err_ti_wati",
    ]
    print(df_sorted[cols].to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"\nTersimpan di: {csv_p}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Eksperimen Peningkatan Akurasi Affix (8 run terarah).")
    ap.add_argument("--groups", nargs="+", choices=ALL_GROUPS, default=ALL_GROUPS)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()

    if args.summary_only:
        buat_ringkasan()
        return

    selected = [e for e in EXPERIMENTS if e[1] in args.groups]
    queue = [e for e in selected if not sudah_selesai(OUT_EXP / e[0])]
    skipped = [e[0] for e in selected if sudah_selesai(OUT_EXP / e[0])]

    print(f"Kelompok dipilih    : {args.groups}")
    print(f"Sudah selesai (skip): {len(skipped)} -> {skipped}")
    print(f"Akan dijalankan     : {len(queue)} run (~{len(queue) * EST_MENIT_PER_RUN:.0f} menit di GPU)")
    for idx, (code, grp, desc, _) in enumerate(queue, 1):
        print(f"  [{idx}/{len(queue)}] {code:<18} [{grp:<8}] {desc}")

    if args.dry_run:
        print("\n[DRY-RUN] Tidak ada training yang dijalankan.")
        buat_ringkasan()
        return

    OUT_EXP.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    for idx, (code, grp, desc, ov) in enumerate(queue, 1):
        rdir = OUT_EXP / code
        print("\n" + "#" * 92)
        print(f"# [{idx}/{len(queue)}] {code} ({grp}) — {desc}")
        print("#" * 92)
        t0 = time.time()
        proc = subprocess.run(bangun_perintah(code, ov), env=env)
        dur = (time.time() - t0) / 60.0
        if sudah_selesai(rdir):
            note = "" if proc.returncode == 0 else f" (catatan: exit teardown={proc.returncode}, output lengkap)"
            print(f"[OK] {code} selesai dalam {dur:.1f} menit{note}")
        else:
            print(f"[GAGAL] {code} tidak menghasilkan output lengkap (exit={proc.returncode})")
            sys.exit(1)

    print(f"\nSeluruh eksperimen selesai dalam {(time.time() - t_all) / 60.0:.1f} menit.")
    buat_ringkasan()


if __name__ == "__main__":
    main()
