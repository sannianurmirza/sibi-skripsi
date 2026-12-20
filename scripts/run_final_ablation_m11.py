"""
Controlled ablations of the M11 configuration.

Runs use the same seed, existing signer folds, training hyperparameters, and data.
Each ablation changes one component from the M11 reference:
  A00: M11 reference
  A01: no lips
  A02: mean pooling instead of temporal attention
  A03: no local hand shape
  A04: no hand/pose velocity
  A05: concat instead of gated fusion
  A06: no lips modality dropout

Run:
  python scripts/run_final_ablation_m11.py

The final CSV reports one overall result per run, aggregated across all test folds.
Per-fold metrics and detailed subsets remain in each run's output directory.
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

SEED = 42
EPOCHS = 120
PATIENCE = 15

M11_ARGS = [
    "--lips-mode", "geo",
    "--fusion", "gated",
    "--add-velocity",
    "--add-hand-local",
    "--lips-dropout", "0.5",
    "--lips-mod-drop", "0.2",
    "--label-smoothing", "0.05",
    "--save-attention",
]

EXPERIMENTS = [
    {"name": "A00_m11_reference", "args": M11_ARGS},
    {"name": "A01_m11_no_lips", "args": [
        "--lips-mode", "none", "--fusion", "gated", "--add-velocity", "--add-hand-local",
        "--label-smoothing", "0.05",
    ]},
    {"name": "A02_m11_no_attention", "args": [
        "--lips-mode", "geo", "--fusion", "gated", "--add-velocity", "--add-hand-local",
        "--lips-dropout", "0.5", "--lips-mod-drop", "0.2", "--label-smoothing", "0.05",
        "--no-attention",
    ]},
    {"name": "A03_m11_no_hand_local", "args": [
        "--lips-mode", "geo", "--fusion", "gated", "--add-velocity",
        "--lips-dropout", "0.5", "--lips-mod-drop", "0.2", "--label-smoothing", "0.05",
    ]},
    {"name": "A04_m11_no_velocity", "args": [
        "--lips-mode", "geo", "--fusion", "gated", "--add-hand-local",
        "--lips-dropout", "0.5", "--lips-mod-drop", "0.2", "--label-smoothing", "0.05",
    ]},
    {"name": "A05_m11_concat_no_gate", "args": [
        "--lips-mode", "geo", "--fusion", "concat", "--add-velocity", "--add-hand-local",
        "--lips-dropout", "0.5", "--lips-mod-drop", "0.2", "--label-smoothing", "0.05",
    ]},
    {"name": "A06_m11_no_modality_dropout", "args": [
        "--lips-mode", "geo", "--fusion", "gated", "--add-velocity", "--add-hand-local",
        "--lips-dropout", "0.5", "--label-smoothing", "0.05",
    ]},
]


def run_experiment(exp: dict) -> bool:
    name = exp["name"]
    cmd = [
        sys.executable,
        str(SCRIPT_TRAIN),
        "--epochs", str(EPOCHS),
        "--patience", str(PATIENCE),
        "--seed", str(SEED),
        "--run-name", name,
    ] + exp["args"]

    print(f"\n{'=' * 68}\nRUN: {name}\n{'=' * 68}")
    print("Command:", " ".join(cmd), flush=True)
    started = time.time()
    proc = subprocess.run(cmd)
    summary_path = RESULTS_DIR / name / "summary.json"
    elapsed = (time.time() - started) / 60

    if proc.returncode == 0 or summary_path.exists():
        note = "" if proc.returncode == 0 else f"; summary exists despite process exit {proc.returncode}"
        print(f"Finished {name} in {elapsed:.1f} min{note}")
        return True
    print(f"FAILED {name}, exit code {proc.returncode}")
    return False


def compile_results() -> None:
    rows = []
    for exp in EXPERIMENTS:
        name = exp["name"]
        run_dir = RESULTS_DIR / name
        summary_path = run_dir / "summary.json"
        metrics_path = run_dir / "fold_metrics.csv"
        config_path = run_dir / "config.json"
        if not (summary_path.exists() and metrics_path.exists()):
            print(f"Missing complete results for {name}; omitted")
            continue

        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        metrics = pd.read_csv(metrics_path)
        overall = metrics[(metrics["subset"] == "semua") & (metrics["n"] > 0)]
        all_summary = summary["semua"]
        config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
        rows.append({
            "Eksperimen": name,
            "Komponen yang diuji": {
                "A00_m11_reference": "M11 lengkap",
                "A01_m11_no_lips": "Tanpa fitur bibir",
                "A02_m11_no_attention": "Mean pooling, tanpa temporal attention",
                "A03_m11_no_hand_local": "Tanpa fitur bentuk tangan lokal",
                "A04_m11_no_velocity": "Tanpa velocity tangan/pose",
                "A05_m11_concat_no_gate": "Concat, tanpa gated fusion",
                "A06_m11_no_modality_dropout": "Tanpa modality dropout bibir",
            }[name],
            "N test": int(all_summary["pooled"]["n"]),
            "Fold": ",".join(map(str, summary["folds"])),
            "Seed": config.get("seed", SEED),
            "Akurasi mean 5-fold (%)": round(float(overall["acc"].mean()) * 100, 4),
            "Akurasi SD 5-fold (poin)": round(float(overall["acc"].std(ddof=1)) * 100, 4),
            "Macro-F1 mean 5-fold (%)": round(float(overall["macro_f1"].mean()) * 100, 4),
            "Macro-F1 SD 5-fold (poin)": round(float(overall["macro_f1"].std(ddof=1)) * 100, 4),
            "Akurasi pooled (%)": round(float(all_summary["pooled"]["acc"]) * 100, 4),
            "Macro-F1 pooled (%)": round(float(all_summary["pooled"]["macro_f1"]) * 100, 4),
            "Epoch terbaik rata-rata": round(float(overall["best_epoch"].mean()), 2),
            "Validasi Macro-F1 rata-rata (%)": round(float(overall["val_f1"].mean()) * 100, 4),
        })

    if not rows:
        print("No complete results to summarize.")
        return

    out_csv = RESULTS_DIR / "RANGKUMAN_ABLASI_M11_KESELURUHAN.csv"
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"\n{'=' * 68}\nOVERALL M11 ABLATION RESULTS\n{'=' * 68}")
    print(df.to_string(index=False))
    print(f"\nSaved: {out_csv}")


if __name__ == "__main__":
    failures = []
    for experiment in EXPERIMENTS:
        if not run_experiment(experiment):
            failures.append(experiment["name"])
    if failures:
        print("\nRuns without complete outputs:", failures)
    compile_results()
