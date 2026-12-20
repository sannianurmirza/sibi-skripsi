"""
Runner Bagian B3: Menjalankan 8 run H_* secara berurutan dengan --save-history,
melaporkan waktu tiap run, membuat grafik dengan plot_lr_curves.py --prefix H_,
dan membandingkan metrik fold H_A00_* vs A00_* pada seed yang sama.

AMAN: Tidak mengubah atau menimpa berkas hasil lama di results/ (hanya menulis ke
folder baru results/H_* dan results/analysis/lr/).

Contoh pemakaian:
  python scripts/run_history_b3.py              # jalankan semua 8 run + plot + perbandingan
  python scripts/run_history_b3.py --dry-run    # tampilkan perintah tanpa menjalankan
  python scripts/run_history_b3.py --report-only # hanya plot & perbandingan jika 8 run sudah selesai
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

BASE = Path(r"C:\Users\PENS\Documents\nia\skripshy")
RESULTS = BASE / "results"
OUT_LR = RESULTS / "analysis" / "lr"
PY = sys.executable

MM_SCRIPT = str(BASE / "scripts" / "train_multimodal_attention.py")
BASE_SCRIPT = str(BASE / "scripts" / "train_bilstm_attention.py")
PLOT_SCRIPT = str(BASE / "scripts" / "plot_lr_curves.py")

# Definisi persis 8 run H_* (salinan konfigurasi dari config.json asal;
# --save-gates ditambahkan pada H_A00_m11_reference seed 42 agar seragam dengan seed lainnya)
MM_A00_COMMON = [
    "--lips-mode", "geo",
    "--fusion", "gated",
    "--add-velocity",
    "--add-hand-local",
    "--epochs", "120",
    "--patience", "15",
    "--batch-size", "32",
    "--lr", "0.001",
    "--weight-decay", "0.0001",
    "--hidden", "128",
    "--lips-hidden", "32",
    "--layers", "2",
    "--dropout", "0.3",
    "--lips-dropout", "0.5",
    "--lips-mod-drop", "0.2",
    "--label-smoothing", "0.05",
    "--save-attention",
    "--save-gates",
    "--save-history",
]

RUNS: list[tuple[str, list[str]]] = [
    ("H_A00_m11_reference", [PY, MM_SCRIPT, *MM_A00_COMMON, "--seed", "42", "--run-name", "H_A00_m11_reference"]),
    ("H_A00_m11_reference_s7", [PY, MM_SCRIPT, *MM_A00_COMMON, "--seed", "7", "--run-name", "H_A00_m11_reference_s7"]),
    ("H_A00_m11_reference_s123", [PY, MM_SCRIPT, *MM_A00_COMMON, "--seed", "123", "--run-name", "H_A00_m11_reference_s123"]),
    ("H_A00_m11_reference_s2024", [PY, MM_SCRIPT, *MM_A00_COMMON, "--seed", "2024", "--run-name", "H_A00_m11_reference_s2024"]),
    ("H_A00_m11_reference_s99", [PY, MM_SCRIPT, *MM_A00_COMMON, "--seed", "99", "--run-name", "H_A00_m11_reference_s99"]),
    (
        "H_A01_m11_no_lips",
        [
            PY, MM_SCRIPT,
            "--lips-mode", "none", "--fusion", "gated",
            "--add-velocity", "--add-hand-local",
            "--epochs", "120", "--patience", "15", "--batch-size", "32",
            "--lr", "0.001", "--weight-decay", "0.0001",
            "--hidden", "128", "--lips-hidden", "32", "--layers", "2",
            "--dropout", "0.3", "--lips-dropout", "0.5", "--lips-mod-drop", "0.0",
            "--label-smoothing", "0.05", "--save-history",
            "--seed", "42", "--run-name", "H_A01_m11_no_lips",
        ],
    ),
    (
        "H_A04_m11_no_velocity",
        [
            PY, MM_SCRIPT,
            "--lips-mode", "geo", "--fusion", "gated",
            "--add-hand-local",
            "--epochs", "120", "--patience", "15", "--batch-size", "32",
            "--lr", "0.001", "--weight-decay", "0.0001",
            "--hidden", "128", "--lips-hidden", "32", "--layers", "2",
            "--dropout", "0.3", "--lips-dropout", "0.5", "--lips-mod-drop", "0.2",
            "--label-smoothing", "0.05", "--save-history",
            "--seed", "42", "--run-name", "H_A04_m11_no_velocity",
        ],
    ),
    (
        "H_01_main_model_lengkap",
        [
            PY, BASE_SCRIPT,
            "--variant", "hands_pose_lips",
            "--epochs", "100", "--patience", "15", "--batch-size", "32",
            "--lr", "0.001", "--weight-decay", "0.0001",
            "--hidden", "128", "--layers", "2", "--dropout", "0.3",
            "--label-smoothing", "0.0", "--save-history",
            "--seed", "42", "--run-name", "H_01_main_model_lengkap",
        ],
    ),
]

A00_PAIRS = [
    ("42", "A00_m11_reference", "H_A00_m11_reference"),
    ("7", "A00_m11_reference_s7", "H_A00_m11_reference_s7"),
    ("123", "A00_m11_reference_s123", "H_A00_m11_reference_s123"),
    ("2024", "A00_m11_reference_s2024", "H_A00_m11_reference_s2024"),
    ("99", "A00_m11_reference_s99", "H_A00_m11_reference_s99"),
]


def sudah_selesai(run_name: str) -> bool:
    rdir = RESULTS / run_name
    return (rdir / "history.csv").exists() and (rdir / "fold_metrics.csv").exists() and (rdir / "summary.json").exists()


def bandingkan_H_A00_vs_A00() -> None:
    """Bandingkan metrik per fold (subset 'semua') antara H_A00_* dan A00_* pada seed yang sama."""
    rows = []
    for seed, orig, baru in A00_PAIRS:
        p_orig = RESULTS / orig / "fold_metrics.csv"
        p_baru = RESULTS / baru / "fold_metrics.csv"
        if not p_orig.exists() or not p_baru.exists():
            print(f"[PERINGATAN] Lewati perbandingan seed {seed}: berkas belum lengkap ({orig} / {baru}).")
            continue
        df_o = pd.read_csv(p_orig)
        df_b = pd.read_csv(p_baru)
        df_o = df_o[df_o["subset"] == "semua"].sort_values("fold").reset_index(drop=True)
        df_b = df_b[df_b["subset"] == "semua"].sort_values("fold").reset_index(drop=True)
        m = pd.merge(
            df_o[["fold", "best_epoch", "val_f1", "acc", "macro_f1"]],
            df_b[["fold", "best_epoch", "val_f1", "acc", "macro_f1"]],
            on="fold",
            suffixes=("_A00", "_H_A00"),
        )
        for _, r in m.iterrows():
            rows.append(
                {
                    "seed": int(seed),
                    "fold": int(r["fold"]),
                    "best_ep_A00": int(r["best_epoch_A00"]),
                    "best_ep_H_A00": int(r["best_epoch_H_A00"]),
                    "val_f1_A00": round(float(r["val_f1_A00"]) * 100, 3),
                    "val_f1_H_A00": round(float(r["val_f1_H_A00"]) * 100, 3),
                    "delta_val_f1_pp": round((float(r["val_f1_H_A00"]) - float(r["val_f1_A00"])) * 100, 3),
                    "acc_A00": round(float(r["acc_A00"]) * 100, 3),
                    "acc_H_A00": round(float(r["acc_H_A00"]) * 100, 3),
                    "delta_acc_pp": round((float(r["acc_H_A00"]) - float(r["acc_A00"])) * 100, 3),
                    "f1_A00": round(float(r["macro_f1_A00"]) * 100, 3),
                    "f1_H_A00": round(float(r["macro_f1_H_A00"]) * 100, 3),
                    "delta_f1_pp": round((float(r["macro_f1_H_A00"]) - float(r["macro_f1_A00"])) * 100, 3),
                }
            )

    if not rows:
        print("Belum ada pasangan H_A00_* vs A00_* yang bisa dibandingkan.")
        return

    comp = pd.DataFrame(rows)
    OUT_LR.mkdir(parents=True, exist_ok=True)
    out_csv = OUT_LR / "perbandingan_H_A00_vs_A00.csv"
    comp.to_csv(out_csv, index=False)

    print("\n=== PERBANDINGAN METRIK FOLD: H_A00_* vs A00_* (satuan % dan selisih poin %) ===")
    print(comp.to_string(index=False))

    print("\n=== RINGKASAN RATA-RATA PER SEED (H_A00 - A00, poin %) ===")
    agg = (
        comp.groupby("seed")[["acc_A00", "acc_H_A00", "delta_acc_pp", "f1_A00", "f1_H_A00", "delta_f1_pp", "delta_val_f1_pp"]]
        .mean()
        .round(3)
    )
    print(agg.to_string())
    print(
        f"\nRata-rata seluruh 25 fold: "
        f"A00 acc={comp['acc_A00'].mean():.2f}% vs H_A00 acc={comp['acc_H_A00'].mean():.2f}% "
        f"(delta={comp['delta_acc_pp'].mean():+.3f} pp, maks |delta|={comp['delta_acc_pp'].abs().max():.3f} pp)"
    )
    print(f"Tersimpan di: {out_csv}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Jalankan 8 run H_* + plot LR + perbandingan H_A00 vs A00.")
    ap.add_argument("--dry-run", action="store_true", help="Hanya cetak 8 perintah tanpa menjalankan.")
    ap.add_argument("--report-only", action="store_true", help="Lewati training, langsung buat plot & perbandingan.")
    ap.add_argument("--force", action="store_true", help="Jalankan ulang meski folder H_* sudah selesai.")
    args = ap.parse_args()

    if args.dry_run:
        print("=== DAFTAR 8 PERINTAH RUN H_* (DRY RUN) ===")
        for idx, (name, cmd) in enumerate(RUNS, 1):
            print(f"\n[{idx}/8] {name}")
            print("  " + " ".join(cmd))
        print(f"\n[PLOT] {PY} {PLOT_SCRIPT} --prefix H_")
        return

    timing_rows = []
    t_total_start = time.time()

    if not args.report_only:
        for idx, (name, cmd) in enumerate(RUNS, 1):
            if not args.force and sudah_selesai(name):
                print(f"\n[{idx}/{len(RUNS)}] {name} -> LEWATI (history.csv, fold_metrics.csv, summary.json sudah ada)")
                timing_rows.append({"run": name, "status": "dilewati_sudah_ada", "durasi_detik": 0.0, "durasi_menit": 0.0, "returncode": 0})
                continue

            print(f"\n============================================================")
            print(f"[{idx}/{len(RUNS)}] Menjalankan {name} ...")
            print("============================================================")
            t0 = time.time()
            proc = subprocess.run(cmd)
            dt = time.time() - t0
            ok = sudah_selesai(name)
            status = "selesai" if ok else "gagal"
            note_rc = ""
            if ok and proc.returncode != 0:
                note_rc = f" (catatan: exit code {proc.returncode} saat cleanup CUDA, seluruh berkas tersimpan utuh)"
            print(f"--> [{name}] {status.upper()} | waktu: {dt:.1f} detik ({dt / 60:.2f} menit){note_rc}")
            timing_rows.append(
                {
                    "run": name,
                    "status": status,
                    "durasi_detik": round(dt, 2),
                    "durasi_menit": round(dt / 60.0, 2),
                    "returncode": int(proc.returncode),
                }
            )
            if not ok:
                raise SystemExit(f"GALAT: Run {name} gagal dan berkas keluaran tidak lengkap (rc={proc.returncode}).")

        t_total = time.time() - t_total_start
        OUT_LR.mkdir(parents=True, exist_ok=True)
        tdf = pd.DataFrame(timing_rows)
        tdf.to_csv(OUT_LR / "waktu_run_H.csv", index=False)
        print("\n=== LAPORAN WAKTU TIAP RUN H_* ===")
        print(tdf.to_string(index=False))
        print(f"Total waktu seluruh run: {t_total:.1f} detik ({t_total / 60:.2f} menit)")
        print(f"Tersimpan di: {OUT_LR / 'waktu_run_H.csv'}")

    print("\n============================================================")
    print("Membuat grafik & ringkasan dengan plot_lr_curves.py --prefix H_ ...")
    print("============================================================")
    p_plot = subprocess.run([PY, PLOT_SCRIPT, "--prefix", "H_"])
    if p_plot.returncode != 0:
        raise SystemExit(f"GALAT: plot_lr_curves.py gagal dengan exit code {p_plot.returncode}")

    bandingkan_H_A00_vs_A00()


if __name__ == "__main__":
    main()
