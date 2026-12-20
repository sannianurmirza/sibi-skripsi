"""
Bagian A: Melengkapi seed yang kurang untuk D01_m11_dup (dup) dan D02_m11_interp (interp)
hingga memiliki 5 seed yang sama dengan A00_m11_reference: {42, 7, 123, 2024, 99}.

Aturan penting:
  - Tidak mengubah atau menimpa berkas hasil yang sudah ada (melewati run yang sudah punya summary.json).
  - Konfigurasi run baru disalin persis dari config.json run seed 42 asalnya; hanya --seed dan --run-name yang diubah.
  - Dijalankan berurutan (1 GPU). Exit code 3221226505 dianggap sukses bila summary.json terbentuk.
  - Tanpa --dry-run, meminta konfirmasi interaktif (ketik "ya") sebelum memulai training.

Contoh pemakaian:
  python scripts/run_short_variants.py --dry-run
  python scripts/run_short_variants.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
import subprocess

import pandas as pd

BASE = Path(r"C:\Users\PENS\Documents\nia\skripshy")
RESULTS = BASE / "results"
OUT_SHORT = RESULTS / "analysis" / "short_video"
MM_SCRIPT = BASE / "scripts" / "train_multimodal_attention.py"
PY = sys.executable

TARGET_SEEDS = [42, 7, 123, 2024, 99]
EST_MENIT_PER_RUN = 3.5

GRUP_TARGET = [
    ("D01_m11_dup", "dup"),
    ("D02_m11_interp", "interp"),
]
GRUP_CEK = [
    ("A00_m11_reference", "pad"),
    ("D01_m11_dup", "dup"),
    ("D02_m11_interp", "interp"),
]


def nama_run(base_group: str, seed: int) -> str:
    """Konvensi penamaan: seed 42 tanpa akhiran; seed lain berakhiran _s<seed>."""
    return base_group if seed == 42 else f"{base_group}_s{seed}"


def sudah_punya_summary(results_dir: Path, run_name: str) -> bool:
    return (results_dir / run_name / "summary.json").exists()


def bangun_perintah_dari_config(cfg: dict, seed: int, run_name: str) -> list[str]:
    """Salin konfigurasi persis dari config.json run seed 42; hanya ganti --seed dan --run-name."""
    cmd = [
        PY,
        str(MM_SCRIPT),
        "--data", str(cfg["data"]),
        "--meta", str(cfg["meta"]),
        "--out-dir", str(cfg["out_dir"]),
        "--run-name", run_name,
        "--lips-mode", str(cfg["lips_mode"]),
        "--fusion", str(cfg["fusion"]),
        "--seed", str(seed),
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
    ]
    if cfg.get("no_z", False):
        cmd.append("--no-z")
    if cfg.get("add_velocity", False):
        cmd.append("--add-velocity")
    if cfg.get("add_hand_local", False):
        cmd.append("--add-hand-local")
    if cfg.get("use_conv", False):
        cmd.append("--use-conv")
    if float(cfg.get("time_warp", 0.0)) > 0:
        cmd.extend(["--time-warp", str(cfg["time_warp"])])
    if float(cfg.get("noise_std", 0.0)) > 0:
        cmd.extend(["--noise-std", str(cfg["noise_std"])])
    if float(cfg.get("scale_jitter", 0.0)) > 0:
        cmd.extend(["--scale-jitter", str(cfg["scale_jitter"])])
    if cfg.get("no_attention", False):
        cmd.append("--no-attention")
    if cfg.get("class_weight", False):
        cmd.append("--class-weight")
    # Hanya sertakan --save-attention / --save-gates bila memang aktif pada run asal
    if cfg.get("save_attention", False):
        cmd.append("--save-attention")
    if cfg.get("save_gates", False):
        cmd.append("--save-gates")
    return cmd


def cetak_kelengkapan_seed(results_dir: Path) -> None:
    rows = []
    for grp, metode in GRUP_CEK:
        ada = [s for s in TARGET_SEEDS if sudah_punya_summary(results_dir, nama_run(grp, s))]
        kurang = [s for s in TARGET_SEEDS if s not in ada]
        rows.append(
            {
                "grup": grp,
                "metode": metode,
                "jumlah_seed": f"{len(ada)}/{len(TARGET_SEEDS)}",
                "seed_ada": ",".join(map(str, ada)) if ada else "-",
                "seed_kurang": ",".join(map(str, kurang)) if kurang else "LENGKAP",
            }
        )
    df = pd.DataFrame(rows)
    print("\n=== TABEL KELENGKAPAN SEED (A00, D01, D02) ===")
    print(df.to_string(index=False))
    if any(r["seed_kurang"] != "LENGKAP" for r in rows):
        print("PERHATIAN: Masih ada seed yang belum lengkap (lihat kolom seed_kurang).")


def main() -> None:
    ap = argparse.ArgumentParser(description="Lengkapi seed D01 & D02 menjadi 5 seed sama dengan A00.")
    ap.add_argument("--results-dir", type=Path, default=RESULTS)
    ap.add_argument("--log-csv", type=Path, default=OUT_SHORT / "log_run.csv")
    ap.add_argument("--dry-run", action="store_true", help="Tampilkan daftar perintah & perkiraan waktu saja, lalu berhenti.")
    args = ap.parse_args()

    cetak_kelengkapan_seed(args.results_dir)

    antrean: list[tuple[str, int, list[str]]] = []
    for grp, _ in GRUP_TARGET:
        cfg_path = args.results_dir / grp / "config.json"
        if not cfg_path.exists():
            raise SystemExit(f"GALAT: config.json tidak ditemukan untuk run asal: {cfg_path}")
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        data_path = Path(cfg["data"])
        if not data_path.exists():
            raise SystemExit(
                f"GALAT: Berkas fitur tidak ditemukan: {data_path}\n"
                "Jalankan dulu: python scripts\\make_short_variants.py"
            )
        for seed in TARGET_SEEDS:
            rname = nama_run(grp, seed)
            if sudah_punya_summary(args.results_dir, rname):
                continue
            cmd = bangun_perintah_dari_config(cfg, seed, rname)
            antrean.append((rname, seed, cmd))

    if not antrean:
        print("\nSemua seed target (42, 7, 123, 2024, 99) untuk D01 dan D02 sudah lengkap (summary.json ada).")
        return

    est_total = len(antrean) * EST_MENIT_PER_RUN
    print(f"\n=== DAFTAR PERINTAH RUN YANG KURANG ({len(antrean)} run | perkiraan ±{est_total:.1f} menit @ ~{EST_MENIT_PER_RUN} mnt/run) ===")
    for i, (rname, seed, cmd) in enumerate(antrean, 1):
        print(f"\n[{i}/{len(antrean)}] {rname} (seed={seed})")
        print("  " + " ".join(cmd))

    if args.dry_run:
        print("\n[DRY-RUN] Selesai menampilkan daftar perintah. Tidak ada training yang dijalankan.")
        return

    jawab = input('\nLanjutkan menjalankan seluruh perintah di atas? Ketik "ya" untuk mulai: ').strip().lower()
    if jawab != "ya":
        print("Dibatalkan oleh pengguna. Tidak ada training yang dijalankan.")
        return

    log_rows = []
    gagal = []
    t_all = time.time()

    for i, (rname, seed, cmd) in enumerate(antrean, 1):
        if sudah_punya_summary(args.results_dir, rname):
            print(f"\n[{i}/{len(antrean)}] {rname} -> LEWATI (summary.json sudah ada)")
            continue
        print(f"\n============================================================")
        print(f"[{i}/{len(antrean)}] Menjalankan {rname} (seed={seed}) ...")
        print("============================================================")
        t0 = time.time()
        proc = subprocess.run(cmd)
        dt = time.time() - t0
        ok = sudah_punya_summary(args.results_dir, rname)
        status = "sukses" if ok else "gagal"
        catatan = ""
        if ok and proc.returncode == 3221226505:
            catatan = "exit_3221226505_cleanup_cuda_tapi_summary_ada"
        elif ok and proc.returncode != 0:
            catatan = f"exit_{proc.returncode}_tapi_summary_ada"
        elif not ok:
            catatan = f"gagal_tanpa_summary_rc_{proc.returncode}"
            gagal.append((rname, proc.returncode))
        print(f"--> [{rname}] {status.upper()} | waktu: {dt:.1f} dtk ({dt / 60:.2f} mnt) | rc={proc.returncode}")
        log_rows.append(
            {
                "run": rname,
                "seed": seed,
                "status": status,
                "durasi_detik": round(dt, 2),
                "durasi_menit": round(dt / 60.0, 2),
                "returncode": int(proc.returncode),
                "catatan": catatan,
            }
        )

    args.log_csv.parent.mkdir(parents=True, exist_ok=True)
    log_df = pd.DataFrame(log_rows)
    if args.log_csv.exists():
        lama = pd.read_csv(args.log_csv)
        log_df = pd.concat([lama, log_df], ignore_index=True)
    log_df.to_csv(args.log_csv, index=False)

    print(f"\nTotal waktu sesi: {(time.time() - t_all) / 60:.2f} menit | log disimpan di: {args.log_csv}")
    if gagal:
        print(f"PERINGATAN: {len(gagal)} run gagal tanpa summary.json: {gagal}")
    cetak_kelengkapan_seed(args.results_dir)


if __name__ == "__main__":
    main()
