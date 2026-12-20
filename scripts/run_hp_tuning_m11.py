"""
PERCOBAAN BARU — Hyperparameter Tuning One-at-a-Time (OFAT) untuk A00_m11_reference (M11).

Tujuan:
  Menguji pengaruh perubahan 1 hiperparameter per run (seed 42 identik, 5-fold sama)
  pada 5 kelompok parameter:
    1. lr               : 5e-4, 2e-3              (baseline: 1e-3)
    2. batch_size       : 16, 64                  (baseline: 32)
    3. regularisasi     : dropout 0.2/0.4; wd 5e-4/1e-3 (baseline: drop 0.3, wd 1e-4)
    4. label_smoothing  : 0.0, 0.1                (baseline: 0.05)
    5. bibir            : lips_hidden 16/64; lips_dropout 0.3/0.7; lips_mode geo_dyn/local_dyn
                          (baseline: lips_hidden 32, lips_dropout 0.5, lips_mode geo)

Aturan metodologi & keamanan:
  - Semua hasil percobaan baru disimpan terisolasi di results/hp_tuning_m11/ (TIDAK menyentuh
    atau menimpa folder results/ lama, features/, maupun data/).
  - Peringkat & pemilihan konfigurasi diurutkan berdasarkan VAL Macro-F1 (BUKAN skor test).
  - Reproduksibilitas seed 42 dijaga: setiap run memakai --seed 42 + PYTHONHASHSEED=42
    pada train_multimodal_attention.py yang sama (terverifikasi identik 100% lintas run).
  - Otomatis melewati (resume) run yang sudah memiliki summary.json.
  - Menangani exit code cleanup CUDA Windows (3221226505) bila summary.json sudah tersimpan.

Contoh pemakaian:
  python scripts/run_hp_tuning_m11.py --dry-run
  python scripts/run_hp_tuning_m11.py                          # jalankan semua 16 run
  python scripts/run_hp_tuning_m11.py --groups lr batch_size   # cicil per kelompok
  python scripts/run_hp_tuning_m11.py --summary-only           # buat tabel rangkuman saja
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

BASE = Path(r"C:\Users\PENS\Documents\nia\skripshy")
RESULTS = BASE / "results"
REF_DIR = RESULTS / "A00_m11_reference"
OUT_HP = RESULTS / "hp_tuning_m11"
MM_SCRIPT = BASE / "scripts" / "train_multimodal_attention.py"
PY = sys.executable

SEED_TETAP = 42
EST_MENIT_PER_RUN = 3.5

# Daftar 16 eksperimen One-at-a-Time (OFAT): (kode_run, kelompok, parameter_diubah, nilai_baru, overrides)
EXPERIMENTS: list[tuple[str, str, str, str, dict]] = [
    # 1. Learning rate (baseline: 0.001)
    ("HP01_lr_5e4", "lr", "lr", "0.0005", {"lr": 0.0005}),
    ("HP02_lr_2e3", "lr", "lr", "0.002", {"lr": 0.002}),
    # 2. Batch size (baseline: 32)
    ("HP03_bs_16", "batch_size", "batch_size", "16", {"batch_size": 16}),
    ("HP04_bs_64", "batch_size", "batch_size", "64", {"batch_size": 64}),
    # 3. Regularisasi umum (baseline: dropout=0.3, weight_decay=0.0001)
    ("HP05_drop_02", "regularisasi", "dropout", "0.2", {"dropout": 0.2}),
    ("HP06_drop_04", "regularisasi", "dropout", "0.4", {"dropout": 0.4}),
    ("HP07_wd_5e4", "regularisasi", "weight_decay", "0.0005", {"weight_decay": 0.0005}),
    ("HP08_wd_1e3", "regularisasi", "weight_decay", "0.001", {"weight_decay": 0.001}),
    # 4. Label smoothing (baseline: 0.05)
    ("HP09_ls_00", "label_smoothing", "label_smoothing", "0.0", {"label_smoothing": 0.0}),
    ("HP10_ls_01", "label_smoothing", "label_smoothing", "0.1", {"label_smoothing": 0.1}),
    # 5. Parameter cabang bibir / fitur (baseline: lips_hidden=32, lips_dropout=0.5, lips_mode=geo)
    ("HP11_lipsh_16", "bibir", "lips_hidden", "16", {"lips_hidden": 16}),
    ("HP12_lipsh_64", "bibir", "lips_hidden", "64", {"lips_hidden": 64}),
    ("HP13_lipsdrop_03", "bibir", "lips_dropout", "0.3", {"lips_dropout": 0.3}),
    ("HP14_lipsdrop_07", "bibir", "lips_dropout", "0.7", {"lips_dropout": 0.7}),
    ("HP15_lipsmode_geodyn", "bibir", "lips_mode", "geo_dyn", {"lips_mode": "geo_dyn"}),
    ("HP16_lipsmode_localdyn", "bibir", "lips_mode", "local_dyn", {"lips_mode": "local_dyn"}),
]

ALL_GROUPS = ["lr", "batch_size", "regularisasi", "label_smoothing", "bibir"]


def muat_config_referensi() -> dict:
    cfg_p = REF_DIR / "config.json"
    if not cfg_p.exists():
        raise SystemExit(f"GALAT: Config referensi tidak ditemukan: {cfg_p}")
    return json.loads(cfg_p.read_text(encoding="utf-8"))


def bangun_perintah(base_cfg: dict, run_name: str, overrides: dict, out_dir: Path) -> list[str]:
    cfg = dict(base_cfg)
    cfg.update(overrides)
    cmd = [
        PY,
        str(MM_SCRIPT),
        "--data", str(cfg["data"]),
        "--meta", str(cfg["meta"]),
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
    return (run_dir / "summary.json").exists() and (run_dir / "fold_metrics.csv").exists()


def baca_baris_hasil(run_dir: Path, nama: str, kelompok: str, param: str, nilai: str) -> dict | None:
    if not sudah_selesai(run_dir):
        return None
    summ = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    fm = pd.read_csv(run_dir / "fold_metrics.csv")
    fm = fm[fm["subset"] == "semua"]
    return {
        "run": nama,
        "kelompok": kelompok,
        "param_diubah": param,
        "nilai": nilai,
        "val_f1_mean": round(float(fm["val_f1"].mean()) * 100.0, 3),
        "val_f1_sd": round(float(fm["val_f1"].std(ddof=1)) * 100.0, 3),
        "best_ep_mean": round(float(fm["best_epoch"].mean()), 1),
        "test_acc_mean": round(float(summ["semua"]["acc_mean"]) * 100.0, 3),
        "test_acc_sd": round(float(summ["semua"]["acc_sd"] or 0.0) * 100.0, 3),
        "test_f1_mean": round(float(summ["semua"]["f1_mean"]) * 100.0, 3),
        "test_Nlt30_acc": round(float(summ["N<30"]["acc_mean"]) * 100.0, 3),
        "test_Nge30_acc": round(float(summ["N>=30"]["acc_mean"]) * 100.0, 3),
    }


def buat_rangkuman(out_dir: Path) -> None:
    rows = []
    ref_row = baca_baris_hasil(REF_DIR, "HP00_ref_A00_m11", "baseline", "(baseline A00)", "default")
    if ref_row is not None:
        rows.append(ref_row)

    for nama, kel, param, nilai, _ in EXPERIMENTS:
        r = baca_baris_hasil(out_dir / nama, nama, kel, param, nilai)
        if r is not None:
            rows.append(r)

    if not rows:
        print("Belum ada hasil HP_* yang selesai di", out_dir)
        return

    df = pd.DataFrame(rows)
    ref_vf1 = float(df[df["run"] == "HP00_ref_A00_m11"]["val_f1_mean"].iloc[0]) if (df["run"] == "HP00_ref_A00_m11").any() else 0.0
    df["delta_val_f1_vs_A00"] = (df["val_f1_mean"] - ref_vf1).round(3)
    # Urutkan berdasarkan VAL Macro-F1 (aturan pemilihan bebas kebocoran test)
    df = df.sort_values("val_f1_mean", ascending=False).reset_index(drop=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_p = out_dir / "RANGKUMAN_HP_TUNING.csv"
    txt_p = out_dir / "ringkasan_hp_tuning.txt"
    df.to_csv(csv_p, index=False)

    teks = (
        "=== RANGKUMAN HYPERPARAMETER TUNING OFAT (DIURUTKAN BERDASARKAN VAL MACRO-F1, SEED 42) ===\n"
        "Catatan: Pemilihan konfigurasi terbaik HARUS memakai val_f1_mean, BUKAN test_acc_mean.\n\n"
        + df.to_string(index=False)
        + "\n\nTerbaik berdasarkan Val Macro-F1: "
        + f"{df.iloc[0]['run']} (val_f1={df.iloc[0]['val_f1_mean']:.3f}%, delta={df.iloc[0]['delta_val_f1_vs_A00']:+.3f} pp vs A00)\n"
    )
    txt_p.write_text(teks, encoding="utf-8")
    print("\n" + teks)
    print(f"Tersimpan di: {csv_p} dan {txt_p}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Hyperparameter Tuning OFAT untuk A00_m11_reference (seed 42 tetap).")
    ap.add_argument("--out-dir", type=Path, default=OUT_HP)
    ap.add_argument("--groups", nargs="*", choices=ALL_GROUPS, default=None, help="Pilih kelompok parameter tertentu (default: semua).")
    ap.add_argument("--dry-run", action="store_true", help="Tampilkan semua perintah & perkiraan waktu tanpa menjalankan.")
    ap.add_argument("--summary-only", action="store_true", help="Hanya susun tabel rangkuman dari hasil yang sudah ada.")
    args = ap.parse_args()

    if args.summary_only:
        buat_rangkuman(args.out_dir)
        return

    base_cfg = muat_config_referensi()
    pilih = set(args.groups) if args.groups else set(ALL_GROUPS)
    daftar = [e for e in EXPERIMENTS if e[1] in pilih]

    antrean = []
    selesai = []
    for nama, kel, param, nilai, ov in daftar:
        if sudah_selesai(args.out_dir / nama):
            selesai.append(nama)
        else:
            cmd = bangun_perintah(base_cfg, nama, ov, args.out_dir)
            antrean.append((nama, kel, param, nilai, cmd))

    print(f"=== PERCOBAAN BARU: HP TUNING OFAT M11 (seed={SEED_TETAP} tetap) ===")
    print(f"Folder output terisolasi : {args.out_dir}")
    print(f"Total eksperimen dipilih : {len(daftar)} | sudah selesai: {len(selesai)} | tersisa: {len(antrean)}")
    if not antrean:
        print("Seluruh eksperimen yang dipilih sudah selesai.")
        buat_rangkuman(args.out_dir)
        return

    est = len(antrean) * EST_MENIT_PER_RUN
    print(f"Perkiraan waktu tersisa  : ±{est:.1f} menit (@ ~{EST_MENIT_PER_RUN} mnt/run pada RTX 2060)\n")
    for idx, (nama, kel, param, nilai, cmd) in enumerate(antrean, 1):
        print(f"[{idx:>2}/{len(antrean)}] {nama:<24} | {kel:<15} | {param}={nilai}")
        if args.dry_run:
            print("    " + " ".join(cmd))

    if args.dry_run:
        print("\n[DRY-RUN] Selesai menampilkan daftar perintah. Tidak ada training yang dijalankan.")
        return

    jawab = input('\nJalankan seluruh percobaan di atas? Ketik "ya" untuk mulai: ').strip().lower()
    if jawab != "ya":
        print("Dibatalkan oleh pengguna.")
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = str(SEED_TETAP)

    log_rows = []
    gagal = []
    t_all = time.time()

    for idx, (nama, kel, param, nilai, cmd) in enumerate(antrean, 1):
        print(f"\n============================================================")
        print(f"[{idx}/{len(antrean)}] Menjalankan {nama} ({param}={nilai}, seed={SEED_TETAP}) ...")
        print("============================================================")
        t0 = time.time()
        proc = subprocess.run(cmd, env=env)
        dt = time.time() - t0
        ok = sudah_selesai(args.out_dir / nama)
        status = "sukses" if ok else "gagal"
        catatan = "exit_3221226505_tapi_summary_ada" if (ok and proc.returncode == 3221226505) else ("" if ok else f"gagal_rc_{proc.returncode}")
        if not ok:
            gagal.append((nama, proc.returncode))
        print(f"--> [{nama}] {status.upper()} | waktu: {dt:.1f} dtk ({dt / 60:.2f} mnt) | rc={proc.returncode}")
        log_rows.append(
            {
                "run": nama,
                "kelompok": kel,
                "param": param,
                "nilai": nilai,
                "seed": SEED_TETAP,
                "status": status,
                "durasi_menit": round(dt / 60.0, 2),
                "returncode": int(proc.returncode),
                "catatan": catatan,
            }
        )

    log_p = args.out_dir / "log_hp_tuning.csv"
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
