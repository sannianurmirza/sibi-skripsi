"""
Eksperimen Tahap 3 (Peningkatan di atas M06_hpl_geo_gated_vel = 95.94%):
  - M11: M06 + Local Hand Shape (bentuk jari relatif pergelangan & skala telapak tangan)
  - M12: M06 + Augmentasi Signer-Independent (time-warp ±20%, scale jitter ±5%, noise 0.02)
  - M13: M06 + Local Hand Shape + Augmentasi Signer-Independent
  - M14: M06 + Local Hand Shape + Augmentasi + Residual Conv1D sebelum BiLSTM + Temporal Attention

Jalankan:
  python scripts/run_multimodal_boost.py
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

BASE_DIR = Path(r"C:\Users\PENS\Documents\nia\skripshy")
SCRIPT_TRAIN = BASE_DIR / "scripts" / "train_multimodal_attention.py"
RESULTS_DIR = BASE_DIR / "results"

EPOCHS = 120
SEED = 42

BASE_M06 = [
    "--lips-mode", "geo",
    "--fusion", "gated",
    "--add-velocity",
    "--lips-dropout", "0.5",
    "--lips-mod-drop", "0.2",
    "--label-smoothing", "0.05",
]

EXPERIMENTS = [
    # 1. Tambah Local Hand Shape (target: pasangan bentuk jari mirip seperti siang/pagi, beli/lihat)
    {
        "name": "M11_m06_handlocal",
        "args": BASE_M06 + ["--add-hand-local"],
    },
    # 2. Tambah Augmentasi Tempo & Skala (target: signer cepat N<30 seperti subject 11, 12, 2, 16)
    {
        "name": "M12_m06_aug",
        "args": BASE_M06 + ["--time-warp", "0.2", "--scale-jitter", "0.05", "--noise-std", "0.02", "--patience", "20"],
    },
    # 3. Gabungan Local Hand Shape + Augmentasi
    {
        "name": "M13_m06_handlocal_aug",
        "args": BASE_M06 + [
            "--add-hand-local",
            "--time-warp", "0.2",
            "--scale-jitter", "0.05",
            "--noise-std", "0.02",
            "--patience", "20",
            "--save-attention",
        ],
    },
    # 4. Gabungan + Residual Conv1D lokal sebelum BiLSTM + Temporal Attention
    {
        "name": "M14_m06_handlocal_aug_conv",
        "args": BASE_M06 + [
            "--add-hand-local",
            "--use-conv",
            "--time-warp", "0.2",
            "--scale-jitter", "0.05",
            "--noise-std", "0.02",
            "--patience", "20",
            "--save-attention",
        ],
    },
]


def run_experiment(exp_name: str, extra_args: list[str]) -> bool:
    print(f"\n{'=' * 68}")
    print(f"MEMULAI EKSPERIMEN: {exp_name}")
    print(f"{'=' * 68}")

    cmd = [
        sys.executable,
        str(SCRIPT_TRAIN),
        "--epochs", str(EPOCHS),
        "--seed", str(SEED),
        "--run-name", exp_name,
    ] + extra_args
    print(f"Perintah: {' '.join(cmd)}\n")

    t0 = time.time()
    proc = subprocess.run(cmd)
    durasi = (time.time() - t0) / 60
    summary_ok = (RESULTS_DIR / exp_name / "summary.json").exists()
    if proc.returncode == 0 or summary_ok:
        note = "" if proc.returncode == 0 else f" (exit code {proc.returncode} saat cleanup, hasil tersimpan)"
        print(f"\nSelesai: {exp_name} (Durasi: {durasi:.1f} menit){note}")
        return True
    print(f"\nGAGAL: {exp_name} (exit code {proc.returncode})")
    return False


def compile_results() -> None:
    print(f"\n{'=' * 68}")
    print("RANGKUMAN PERBANDINGAN M06 vs PENINGKATAN TAHAP 3 (5-FOLD PER SIGNER)")
    print(f"{'=' * 68}")

    compare_runs = [
        "01_main_model_lengkap",
        "02_tanpa_bibir",
        "M06_hpl_geo_gated_vel",
        "M08_abl_gated_vel_no_lips",
        "M09_abl_gated_vel_no_attn",
    ] + [e["name"] for e in EXPERIMENTS]

    rows = []
    for name in compare_runs:
        sp = RESULTS_DIR / name / "summary.json"
        if not sp.exists():
            continue
        data = json.loads(sp.read_text(encoding="utf-8"))
        all_d = data.get("semua", {})
        short_d = data.get("N<30", {})
        long_d = data.get("N>=30", {})
        rows.append(
            {
                "Eksperimen": name,
                "Acc": f"{all_d.get('acc_mean', 0) * 100:.2f}% ± {(all_d.get('acc_sd') or 0) * 100:.2f}%",
                "Macro-F1": f"{all_d.get('f1_mean', 0) * 100:.2f}% ± {(all_d.get('f1_sd') or 0) * 100:.2f}%",
                "Acc N<30": f"{short_d.get('acc_mean', 0) * 100:.2f}%",
                "Acc N>=30": f"{long_d.get('acc_mean', 0) * 100:.2f}%",
            }
        )

    df = pd.DataFrame(rows)
    out_csv = RESULTS_DIR / "RANGKUMAN_MULTIMODAL_BOOST.csv"
    df.to_csv(out_csv, index=False)
    print(df.to_string(index=False))
    print(f"\nTersimpan di: {out_csv}")


if __name__ == "__main__":
    gagal = []
    for exp in EXPERIMENTS:
        if not run_experiment(exp["name"], exp["args"]):
            gagal.append(exp["name"])
    if gagal:
        print(f"\nEksperimen gagal: {gagal}")
    compile_results()
