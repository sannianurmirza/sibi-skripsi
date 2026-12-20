"""
Eksperimen Tahap 2:
  - M06: Gated Fusion (juara arsitektur M03) + Velocity + Label Smoothing + Temporal Attention
  - M07: Gated Fusion (geo_dyn) + Velocity + Label Smoothing + Temporal Attention
  - M08: Ablasi adil M06 TANPA fitur bibir (lips_mode=none, arsitektur + velocity + label smoothing sama persis)
  - M09: Ablasi adil M06 TANPA Temporal Attention (mean pooling)
  - M10: Ablasi adil M05 (two_stream) TANPA fitur bibir (lips_mode=none)

Jalankan:
  python scripts/run_multimodal_ablation.py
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
    # 1. Kandidat Utama: Gated Fusion + Lips Geo + Velocity + Label Smoothing + Temporal Attention
    {
        "name": "M06_hpl_geo_gated_vel",
        "args": [
            "--lips-mode", "geo",
            "--fusion", "gated",
            "--add-velocity",
            "--lips-dropout", "0.5",
            "--lips-mod-drop", "0.2",
            "--label-smoothing", "0.05",
            "--save-attention",
        ],
    },
    # 2. Kandidat Utama Alt: Gated Fusion + Lips Geo-Dyn + Velocity + Label Smoothing + Temporal Attention
    {
        "name": "M07_hpl_geodyn_gated_vel",
        "args": [
            "--lips-mode", "geo_dyn",
            "--fusion", "gated",
            "--add-velocity",
            "--lips-dropout", "0.5",
            "--lips-mod-drop", "0.2",
            "--label-smoothing", "0.05",
        ],
    },
    # 3. Ablasi Adil M06: TANPA BIBIR (hp_proj + LayerNorm + BiLSTM + Velocity + Label Smoothing + Attention sama persis)
    {
        "name": "M08_abl_gated_vel_no_lips",
        "args": [
            "--lips-mode", "none",
            "--fusion", "gated",
            "--add-velocity",
            "--label-smoothing", "0.05",
        ],
    },
    # 4. Ablasi Adil M06: TANPA TEMPORAL ATTENTION (mean pooling)
    {
        "name": "M09_abl_gated_vel_no_attn",
        "args": [
            "--lips-mode", "geo",
            "--fusion", "gated",
            "--add-velocity",
            "--lips-dropout", "0.5",
            "--lips-mod-drop", "0.2",
            "--label-smoothing", "0.05",
            "--no-attention",
        ],
    },
    # 5. Ablasi Adil M05 (Two-Stream): TANPA BIBIR (BiLSTM + Velocity + Label Smoothing + Attention sama persis)
    {
        "name": "M10_abl_twostream_vel_no_lips",
        "args": [
            "--lips-mode", "none",
            "--fusion", "two_stream",
            "--add-velocity",
            "--label-smoothing", "0.05",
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
    print("RANGKUMAN LENGKAP MULTIMODAL & ABLASI KONTROL (5-FOLD PER SIGNER)")
    print(f"{'=' * 68}")

    all_runs = [
        "01_main_model_lengkap",
        "02_tanpa_bibir",
        "03_hanya_tangan",
        "05_tanpa_attention",
        "M01_hpl_geo_concat",
        "M02_hpl_geodyn_concat",
        "M03_hpl_geo_gated",
        "M04_hpl_geodyn_twostream",
        "M05_hpl_geodyn_twostream_vel",
    ] + [e["name"] for e in EXPERIMENTS]

    rows = []
    for name in all_runs:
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
    out_csv = RESULTS_DIR / "RANGKUMAN_MULTIMODAL_LENGKAP.csv"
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
