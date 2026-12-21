r"""
Paket Cepat Hyperparameter & Regularisasi Tuning khusus Model Terbaik:
  D01_m11_dup_s2024 (M11 + Duplicate N<30, seed=2024 tetap)

Fokus eksperimen (8 run, ±25 menit total di GPU CUDA):
  - Jalur 1 (Tanpa ubah arsitektur inti M11):
      * optim     : batch_size=64; lr=5e-4
      * reg       : dropout=0.4 + weight_decay=3e-4..5e-4 + label_smoothing=0.08
      * kapasitas : hidden=96 (lebih ramping); residual Conv1D (--use-conv)
  - Jalur 2 (Augmentasi spasial/temporal ringan untuk menekan Train Acc 100% & gap):
      * aug       : noise_std + scale_jitter ringan (+ time_warp sangat kecil 0.05)

Keamanan & metodologi:
  - Output terisolasi di results/hp_tuning_d01_dup/ (TIDAK menimpa folder hasil lama).
  - Otomatis menyimpan --save-history untuk analisis overfitting lengkap:
    Train Acc, Val Acc, Val F1, Test Acc, Gap (Train-Val, Train-Test, Val-Test),
    Val Loss terbaik, dan Val Loss Drift hingga early stopping.
  - Otomatis resume (melewati run yang sudah selesai).
  - Peringkat resmi diurutkan berdasarkan VAL Macro-F1 (bebas kebocoran test).

Contoh perintah:
  .\.venv\Scripts\python.exe scripts/run_hp_tuning_d01_dup.py --dry-run
  .\.venv\Scripts\python.exe scripts/run_hp_tuning_d01_dup.py
  .\.venv\Scripts\python.exe scripts/run_hp_tuning_d01_dup.py --groups aug reg
  .\.venv\Scripts\python.exe scripts/run_hp_tuning_d01_dup.py --summary-only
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

BASE = Path(r"C:\Users\PENS\Documents\nia\skripshy")
RESULTS = BASE / "results"
REF_DIR = RESULTS / "H2_D01_m11_dup_s2024"
REF_FALLBACK = RESULTS / "D01_m11_dup_s2024"
OUT_HP = RESULTS / "hp_tuning_d01_dup"
MM_SCRIPT = BASE / "scripts" / "train_multimodal_attention.py"
PY = sys.executable

SEED_TETAP = 2024
EST_MENIT_PER_RUN = 3.2

# 8 eksperimen Paket Cepat: (kode_run, kelompok, deskripsi_singkat, overrides)
EXPERIMENTS: list[tuple[str, str, str, dict]] = [
    # Jalur 1: Optimasi & Batch Size
    (
        "D_HP01_bs64",
        "optim",
        "batch_size=64",
        {"batch_size": 64},
    ),
    (
        "D_HP02_lr5e4",
        "optim",
        "lr=5e-4",
        {"lr": 0.0005},
    ),
    # Jalur 1: Regularisasi lebih kuat
    (
        "D_HP03_bs64_drop04",
        "reg",
        "bs=64, drop=0.4, wd=3e-4",
        {"batch_size": 64, "dropout": 0.4, "weight_decay": 0.0003},
    ),
    (
        "D_HP04_smooth_reg",
        "reg",
        "lr=5e-4, drop=0.4, wd=5e-4, ls=0.08",
        {"lr": 0.0005, "dropout": 0.4, "weight_decay": 0.0005, "label_smoothing": 0.08},
    ),
    # Jalur 1: Kapasitas / Conv1D bawaan M11
    (
        "D_HP05_slim_h96",
        "kapasitas",
        "hidden=96, bs=64, drop=0.35",
        {"hidden": 96, "batch_size": 64, "dropout": 0.35},
    ),
    (
        "D_HP06_conv1d_bs64",
        "kapasitas",
        "use_conv=True, bs=64, drop=0.35",
        {"use_conv": True, "batch_size": 64, "dropout": 0.35},
    ),
    # Jalur 2: Augmentasi ringan (menekan Train Acc 100% & bantu webcam)
    (
        "D_HP07_aug_ringan",
        "aug",
        "noise=0.015, scale=0.04, bs=64",
        {"noise_std": 0.015, "scale_jitter": 0.04, "time_warp": 0.0, "batch_size": 64},
    ),
    (
        "D_HP08_aug_reg",
        "aug",
        "noise=0.02, scale=0.05, warp=0.05, drop=0.35, wd=3e-4, bs=64",
        {
            "noise_std": 0.02,
            "scale_jitter": 0.05,
            "time_warp": 0.05,
            "dropout": 0.35,
            "weight_decay": 0.0003,
            "batch_size": 64,
        },
    ),
]

ALL_GROUPS = ["optim", "reg", "kapasitas", "aug"]


def muat_config_referensi() -> dict:
    for d in (REF_DIR, REF_FALLBACK):
        cfg_p = d / "config.json"
        if cfg_p.exists():
            return json.loads(cfg_p.read_text(encoding="utf-8"))
    raise SystemExit(f"GALAT: Config referensi D01 tidak ditemukan di {REF_DIR} atau {REF_FALLBACK}")


def _abs_path(p_str: str) -> str:
    p = Path(p_str)
    return str(p if p.is_absolute() else (BASE / p))


def bangun_perintah(base_cfg: dict, run_name: str, overrides: dict, out_dir: Path) -> list[str]:
    cfg = dict(base_cfg)
    cfg.update(overrides)
    cmd = [
        PY,
        str(MM_SCRIPT),
        "--data", _abs_path(str(cfg["data"])),
        "--meta", _abs_path(str(cfg["meta"])),
        "--out-dir", str(out_dir),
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
        "--time-warp", str(cfg.get("time_warp", 0.0)),
        "--noise-std", str(cfg.get("noise_std", 0.0)),
        "--scale-jitter", str(cfg.get("scale_jitter", 0.0)),
        "--device", str(cfg.get("device", "auto")),
        "--save-history",
    ]
    if cfg.get("no_z", False):
        cmd.append("--no-z")
    if cfg.get("add_velocity", False):
        cmd.append("--add-velocity")
    if cfg.get("add_hand_local", False):
        cmd.append("--add-hand-local")
    if cfg.get("use_conv", False):
        cmd.append("--use-conv")
    if cfg.get("no_attention", False):
        cmd.append("--no-attention")
    if cfg.get("class_weight", False):
        cmd.append("--class-weight")
    return cmd


def sudah_selesai(run_dir: Path) -> bool:
    return (
        (run_dir / "summary.json").exists()
        and (run_dir / "fold_metrics.csv").exists()
        and (run_dir / "history.csv").exists()
    )


def baca_baris_hasil(run_dir: Path, nama: str, kelompok: str, deskripsi: str) -> dict | None:
    if not sudah_selesai(run_dir):
        return None
    summ = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    fm = pd.read_csv(run_dir / "fold_metrics.csv")
    fm = fm[fm["subset"] == "semua"].set_index("fold")
    h = pd.read_csv(run_dir / "history.csv")

    tr_accs, va_accs, te_accs, vl_bests, vl_drifts = [], [], [], [], []
    for f in sorted(fm.index):
        g = h[h["fold"] == f].sort_values("epoch")
        is_best = g["is_best"].astype(str).str.lower().isin(["true", "1", "yes"])
        b = g[is_best].iloc[-1] if is_best.any() else g.loc[g["val_f1"].idxmax()]
        last = g.iloc[-1]
        tr_accs.append(float(b["train_acc"]) * 100.0 if "train_acc" in g.columns else np.nan)
        va_accs.append(float(b["val_acc"]) * 100.0)
        te_accs.append(float(fm.loc[f, "acc"]) * 100.0)
        vl_bests.append(float(b["val_loss"]))
        vl_drifts.append(float(last["val_loss"] - b["val_loss"]))

    tr_m = float(np.nanmean(tr_accs))
    va_m = float(np.mean(va_accs))
    te_m = float(np.mean(te_accs))

    return {
        "run": nama,
        "kelompok": kelompok,
        "perubahan": deskripsi,
        "train_acc": round(tr_m, 2),
        "val_acc": round(va_m, 2),
        "val_f1": round(float(fm["val_f1"].mean()) * 100.0, 2),
        "test_pooled_acc": round(float(summ["semua"]["pooled"]["acc"]) * 100.0, 2),
        "test_mean_acc": round(te_m, 2),
        "test_sd": round(float(summ["semua"]["acc_sd"] or 0.0) * 100.0, 2),
        "test_Nlt30": round(float(summ["N<30"]["pooled"]["acc"]) * 100.0, 2),
        "gap_tr_va": round(tr_m - va_m, 2),
        "gap_tr_te": round(tr_m - te_m, 2),
        "gap_va_te": round(va_m - te_m, 2),
        "vloss_best": round(float(np.mean(vl_bests)), 3),
        "vloss_drift": round(float(np.mean(vl_drifts)), 3),
        "best_ep": round(float(fm["best_epoch"].mean()), 1),
    }


def buat_rangkuman(out_dir: Path) -> None:
    rows = []
    ref_row = baca_baris_hasil(REF_DIR, "D_HP00_ref_D01_s2024", "baseline", "(baseline D01 dup)")
    if ref_row is not None:
        rows.append(ref_row)

    for nama, kel, desk, _ in EXPERIMENTS:
        r = baca_baris_hasil(out_dir / nama, nama, kel, desk)
        if r is not None:
            rows.append(r)

    if not rows:
        print("Belum ada hasil selesai di", out_dir)
        return

    df = pd.DataFrame(rows)
    ref_vf1 = float(df[df["run"] == "D_HP00_ref_D01_s2024"]["val_f1"].iloc[0]) if (df["run"] == "D_HP00_ref_D01_s2024").any() else 0.0
    df["d_val_f1"] = (df["val_f1"] - ref_vf1).round(2)
    df = df.sort_values(["val_f1", "gap_tr_te"], ascending=[False, True]).reset_index(drop=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_p = out_dir / "RANGKUMAN_HP_D01_DUP.csv"
    txt_p = out_dir / "ringkasan_hp_d01_dup.txt"
    df.to_csv(csv_p, index=False)

    cols_show = [
        "run", "kelompok", "train_acc", "val_acc", "val_f1", "d_val_f1",
        "test_pooled_acc", "test_sd", "test_Nlt30", "gap_tr_va", "gap_tr_te",
        "vloss_best", "vloss_drift", "best_ep",
    ]
    teks = (
        "=== RANGKUMAN TUNING PAKET CEPAT — D01 DUPLICATE (SEED 2024, URUT VAL MACRO-F1) ===\n"
        "Catatan: Pilih model terbaik berdasarkan val_f1 tinggi + gap_tr_te & vloss_drift kecil.\n\n"
        + df[cols_show].to_string(index=False)
        + f"\n\nTerbaik (Val F1): {df.iloc[0]['run']} | val_f1={df.iloc[0]['val_f1']:.2f}% "
        + f"| test_pooled_acc={df.iloc[0]['test_pooled_acc']:.2f}% | train_acc={df.iloc[0]['train_acc']:.2f}% "
        + f"| gap_tr_te={df.iloc[0]['gap_tr_te']:.2f} pp | vloss_drift={df.iloc[0]['vloss_drift']:+.3f}\n"
    )
    txt_p.write_text(teks, encoding="utf-8")
    print("\n" + teks)
    print(f"Tersimpan di:\n  - {csv_p}\n  - {txt_p}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Paket Cepat Tuning Anti-Overfit untuk D01 Duplicate (seed 2024).")
    ap.add_argument("--out-dir", type=Path, default=OUT_HP)
    ap.add_argument("--groups", nargs="*", choices=ALL_GROUPS, default=None, help="Pilih kelompok tertentu (default: semua).")
    ap.add_argument("--only", nargs="*", default=None, help="Jalankan kode run tertentu saja (mis. D_HP01_bs64 D_HP07_aug_ringan).")
    ap.add_argument("--dry-run", action="store_true", help="Tampilkan daftar eksperimen & perintah tanpa menjalankan training.")
    ap.add_argument("--summary-only", action="store_true", help="Susun tabel rangkuman dari hasil yang sudah selesai.")
    ap.add_argument("--yes", action="store_true", help="Lewati konfirmasi interaktif.")
    args = ap.parse_args()

    if args.summary_only:
        buat_rangkuman(args.out_dir)
        return

    base_cfg = muat_config_referensi()
    pilih_g = set(args.groups) if args.groups else set(ALL_GROUPS)
    pilih_only = set(args.only) if args.only else None

    daftar = [
        e for e in EXPERIMENTS
        if (e[1] in pilih_g) and (pilih_only is None or e[0] in pilih_only)
    ]
    if not daftar:
        raise SystemExit("Tidak ada eksperimen yang cocok dengan filter --groups / --only.")

    antrean, selesai = [], []
    for nama, kel, desk, ov in daftar:
        if sudah_selesai(args.out_dir / nama):
            selesai.append(nama)
        else:
            antrean.append((nama, kel, desk, bangun_perintah(base_cfg, nama, ov, args.out_dir)))

    print(f"=== PAKET CEPAT TUNING D01 DUPLICATE (seed={SEED_TETAP}) ===")
    print(f"Output terisolasi : {args.out_dir}")
    print(f"Total dipilih     : {len(daftar)} | sudah selesai: {len(selesai)} | tersisa: {len(antrean)}")
    if not antrean:
        print("Semua eksperimen yang dipilih sudah selesai.")
        buat_rangkuman(args.out_dir)
        return

    est = len(antrean) * EST_MENIT_PER_RUN
    print(f"Perkiraan waktu   : ±{est:.1f} menit (@ ~{EST_MENIT_PER_RUN} mnt/run di GPU CUDA)\n")
    for idx, (nama, kel, desk, cmd) in enumerate(antrean, 1):
        print(f"[{idx:>2}/{len(antrean)}] {nama:<20} | {kel:<10} | {desk}")
        if args.dry_run:
            print("    " + " ".join(cmd))

    if args.dry_run:
        print("\n[DRY-RUN] Tidak ada training yang dijalankan.")
        return

    if not args.yes:
        jawab = input('\nJalankan seluruh percobaan di atas? Ketik "ya" untuk mulai: ').strip().lower()
        if jawab != "ya":
            print("Dibatalkan oleh pengguna.")
            return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = str(SEED_TETAP)

    log_rows, gagal = [], []
    t_all = time.time()

    for idx, (nama, kel, desk, cmd) in enumerate(antrean, 1):
        print("\n" + "=" * 68)
        print(f"[{idx}/{len(antrean)}] Menjalankan {nama} ({desk}) ...")
        print("=" * 68)
        t0 = time.time()
        proc = subprocess.run(cmd, env=env)
        dt = time.time() - t0
        ok = sudah_selesai(args.out_dir / nama)
        status = "sukses" if ok else "gagal"
        catatan = f"exit_{proc.returncode}_tapi_hasil_lengkap" if (ok and proc.returncode != 0) else ("" if ok else f"gagal_rc_{proc.returncode}")
        if not ok:
            gagal.append((nama, proc.returncode))
        print(f"--> [{nama}] {status.upper()} | durasi: {dt / 60:.2f} menit | rc={proc.returncode}")
        log_rows.append(
            {
                "run": nama,
                "kelompok": kel,
                "perubahan": desk,
                "seed": SEED_TETAP,
                "status": status,
                "durasi_menit": round(dt / 60.0, 2),
                "returncode": int(proc.returncode),
                "catatan": catatan,
            }
        )

    log_p = args.out_dir / "log_hp_d01_dup.csv"
    ldf = pd.DataFrame(log_rows)
    if log_p.exists():
        ldf = pd.concat([pd.read_csv(log_p), ldf], ignore_index=True)
    ldf.to_csv(log_p, index=False)

    print(f"\nTotal waktu sesi: {(time.time() - t_all) / 60:.2f} menit | log: {log_p}")
    if gagal:
        print(f"PERINGATAN: {len(gagal)} run gagal: {gagal}")
    buat_rangkuman(args.out_dir)


if __name__ == "__main__":
    main()
