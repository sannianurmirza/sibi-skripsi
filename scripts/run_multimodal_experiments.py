"""
Runner eksperimen bertahap untuk meningkatkan model utama:
Hands + Upper Pose + Lips + Temporal Attention (5-Fold per Signer).

Jalankan:
  python scripts/run_multimodal_experiments.py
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

EPOCHS = 100
SEED = 42

EXPERIMENTS = [
    # 1. Perbaikan fitur bibir (geometris + video-centered + velocity = 15 fitur) + concat + Attention
    {
        "name": "M01_hpl_geo_concat",
        "args": ["--lips-mode", "geo", "--fusion", "concat"],
    },
    # 2. Fitur bibir dinamik murni (video-centered + velocity = 10 fitur, bias signer terendah) + concat + Attention
    {
        "name": "M02_hpl_geodyn_concat",
        "args": ["--lips-mode", "geo_dyn", "--fusion", "concat"],
    },
    # 3. Fitur bibir geometris + Gated Fusion (proyeksi terpisah + gate bibir) + Attention
    {
        "name": "M03_hpl_geo_gated",
        "args": ["--lips-mode", "geo", "--fusion", "gated", "--lips-dropout", "0.5", "--lips-mod-drop", "0.2"],
    },
    # 4. Two-Stream BiLSTM (stream utama hands+pose, stream ringan lips) + Gated Fusion + Attention
    {
        "name": "M04_hpl_geodyn_twostream",
        "args": ["--lips-mode", "geo_dyn", "--fusion", "two_stream", "--lips-dropout", "0.5", "--lips-mod-drop", "0.2"],
    },
    # 5. Two-Stream BiLSTM + Velocity hands+pose + Label Smoothing + Attention
    {
        "name": "M05_hpl_geodyn_twostream_vel",
        "args": [
            "--lips-mode", "geo_dyn",
            "--fusion", "two_stream",
            "--add-velocity",
            "--lips-dropout", "0.5",
            "--lips-mod-drop", "0.2",
            "--label-smoothing", "0.05",
        ],
    },
]


def run_experiment(exp_name: str, extra_args: list[str]) -> bool:
    print(f"\n{'=' * 65}")
    print(f"MEMULAI EKSPERIMEN: {exp_name}")
    print(f"{'=' * 65}")

    cmd = [
        sys.executable,
        str(SCRIPT_TRAIN),
        "--epochs", str(EPOCHS),
        "--seed", str(SEED),
        "--run-name", exp_name,
    ] + extra_args
    print(f"Perintah: {' '.join(cmd)}\n")

    t0 = time.time()
    try:
        subprocess.run(cmd, check=True)
        print(f"\nSelesai: {exp_name} (Durasi: {(time.time() - t0) / 60:.1f} menit)")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\nGAGAL: {exp_name}. Error: {e}")
        return False


def compile_results() -> None:
    print(f"\n{'=' * 65}")
    print("RANGKUMAN HASIL MULTIMODAL (5-FOLD CROSS VALIDATION)")
    print(f"{'=' * 65}")

    # Sertakan baseline lama untuk perbandingan langsung
    compare_runs = ["01_main_model_lengkap", "02_tanpa_bibir", "03_hanya_tangan"] + [e["name"] for e in EXPERIMENTS]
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

    if not rows:
        print("Belum ada hasil untuk dirangkum.")
        return

    df = pd.DataFrame(rows)
    out_csv = RESULTS_DIR / "RANGKUMAN_MULTIMODAL.csv"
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
