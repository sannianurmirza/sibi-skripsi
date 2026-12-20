"""
Master Orchestrator untuk menjalankan SELURUH 11 Evaluasi Skripsi (Model M11).

Fitur Aman & Efisien:
  - OTOMATIS RESUME: setiap run yang sudah punya summary.json & predictions.csv otomatis dilewati
    (tidak mengulang seed 42 A00-A06 yang sudah selesai; bisa dihentikan kapan saja dan dilanjutkan).
  - Dapat dijalankan sekaligus atau per tahap (--stage).

Tahapan (--stage):
  1. prep       : Buat dataset varian video pendek (dup, interp) & partisi signer baru (refold ARI<=0.4 & LOSO)
  2. baseline   : Jalankan baseline yang belum ada (B01_hands_meanpool: tangan saja + mean pooling, Evaluasi 5)
                  serta seed tambahan untuk baseline utama agar adil
  3. multiseed  : Jalankan A00-A06 pada 4 seed tambahan [7, 123, 2024, 99] -> total 5 seed [42, 7, 123, 2024, 99]
                  (Evaluasi 1, 6, 8)
  4. short      : Jalankan M11 pada features_norm_dup.npz (D01_m11_dup) & features_norm_interp.npz (D02_m11_interp)
                  pada 3 seed [42, 7, 123] (Evaluasi 7)
  5. robustness : Jalankan M11 & Tanpa-Bibir pada partisi signer baru (@refold7, 3 seed) + opsional @loso (22 fold)
                  (Evaluasi 9)
  6. report     : Jalankan compare_runs.py (Evaluasi 1-9), analyze_interpretation.py (Evaluasi 10),
                  dan benchmark_efficiency.py (Evaluasi 11)

Cara pakai:
  python scripts/run_complete_evaluation.py                     # jalankan semua tahap berurutan
  python scripts/run_complete_evaluation.py --skip-loso         # lewati 22-fold LOSO jika ingin lebih cepat
  python scripts/run_complete_evaluation.py --stage report      # langsung buat semua tabel & grafik dari run yang sudah ada
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

BASE_DIR = Path(r"C:\Users\PENS\Documents\nia\skripshy")
SCRIPTS_DIR = BASE_DIR / "scripts"
FEATURES_DIR = BASE_DIR / "features"
RESULTS_DIR = BASE_DIR / "results"

SCRIPT_MM = SCRIPTS_DIR / "train_multimodal_attention.py"
SCRIPT_BASE = SCRIPTS_DIR / "train_bilstm_attention.py"

EXTRA_SEEDS = [7, 123, 2024, 99]  # seed 42 sudah dijalankan sebelumnya -> total 5 seed
SHORT_AND_REFOLD_SEEDS = [42, 7, 123]  # 3 seed x 5 fold = 15 pasangan fold (cukup untuk Wilcoxon & bootstrap)

EPOCHS_M11 = 120
PATIENCE_M11 = 15

M11_ABLATIONS = [
    (
        "A00_m11_reference",
        [
            "--lips-mode", "geo", "--fusion", "gated", "--add-velocity", "--add-hand-local",
            "--lips-dropout", "0.5", "--lips-mod-drop", "0.2", "--label-smoothing", "0.05",
            "--save-attention", "--save-gates",
        ],
    ),
    (
        "A01_m11_no_lips",
        [
            "--lips-mode", "none", "--fusion", "gated", "--add-velocity", "--add-hand-local",
            "--label-smoothing", "0.05",
        ],
    ),
    (
        "A02_m11_no_attention",
        [
            "--lips-mode", "geo", "--fusion", "gated", "--add-velocity", "--add-hand-local",
            "--lips-dropout", "0.5", "--lips-mod-drop", "0.2", "--label-smoothing", "0.05",
            "--no-attention",
        ],
    ),
    (
        "A03_m11_no_hand_local",
        [
            "--lips-mode", "geo", "--fusion", "gated", "--add-velocity",
            "--lips-dropout", "0.5", "--lips-mod-drop", "0.2", "--label-smoothing", "0.05",
        ],
    ),
    (
        "A04_m11_no_velocity",
        [
            "--lips-mode", "geo", "--fusion", "gated", "--add-hand-local",
            "--lips-dropout", "0.5", "--lips-mod-drop", "0.2", "--label-smoothing", "0.05",
        ],
    ),
    (
        "A05_m11_concat_no_gate",
        [
            "--lips-mode", "geo", "--fusion", "concat", "--add-velocity", "--add-hand-local",
            "--lips-dropout", "0.5", "--lips-mod-drop", "0.2", "--label-smoothing", "0.05",
        ],
    ),
    (
        "A06_m11_no_modality_dropout",
        [
            "--lips-mode", "geo", "--fusion", "gated", "--add-velocity", "--add-hand-local",
            "--lips-dropout", "0.5", "--label-smoothing", "0.05",
        ],
    ),
]

M11_CORE_ARGS = [
    "--lips-mode", "geo", "--fusion", "gated", "--add-velocity", "--add-hand-local",
    "--lips-dropout", "0.5", "--lips-mod-drop", "0.2", "--label-smoothing", "0.05",
]

NO_LIPS_CORE_ARGS = [
    "--lips-mode", "none", "--fusion", "gated", "--add-velocity", "--add-hand-local",
    "--label-smoothing", "0.05",
]


def is_run_done(run_name: str) -> bool:
    rdir = RESULTS_DIR / run_name
    return (rdir / "summary.json").exists() and (rdir / "predictions.csv").exists()


def run_Name(base: str, seed: int) -> str:
    return base if seed == 42 else f"{base}_s{seed}"


def exec_cmd(cmd: list[str], check_run_dir: str | None = None, force: bool = False) -> bool:
    if check_run_dir and not force and is_run_done(check_run_dir):
        print(f"[SKIP - sudah selesai] {check_run_dir}")
        return True

    label = check_run_dir or Path(cmd[1]).name
    print(f"\n{'=' * 70}\nJALANKAN: {label}\nPerintah: {' '.join(cmd)}\n{'=' * 70}", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd)
    dt = (time.time() - t0) / 60.0

    if check_run_dir:
        ok = is_run_done(check_run_dir)
    else:
        ok = proc.returncode == 0

    if ok:
        note = "" if proc.returncode == 0 else f" (cleanup exit {proc.returncode}, hasil lengkap)"
        print(f"[OK] {label} selesai dalam {dt:.1f} menit{note}")
        return True
    print(f"[GAGAL] {label} (exit code {proc.returncode})")
    return False


def stage_prep() -> None:
    dup_p = FEATURES_DIR / "features_norm_dup.npz"
    interp_p = FEATURES_DIR / "features_norm_interp.npz"
    if not (dup_p.exists() and interp_p.exists()):
        exec_cmd([sys.executable, str(SCRIPTS_DIR / "make_short_variants.py")])
    else:
        print("[SKIP] features_norm_dup.npz & features_norm_interp.npz sudah ada.")

    refold_p = FEATURES_DIR / "features_norm_refold7.npz"
    if not refold_p.exists():
        exec_cmd(
            [
                sys.executable,
                str(SCRIPTS_DIR / "refold.py"),
                "--seed", "7",
                "--max-ari", "0.4",
                "--output", str(refold_p),
            ]
        )
    else:
        print("[SKIP] features_norm_refold7.npz sudah ada.")

    loso_p = FEATURES_DIR / "features_norm_loso.npz"
    if not loso_p.exists():
        exec_cmd(
            [
                sys.executable,
                str(SCRIPTS_DIR / "refold.py"),
                "--loso",
                "--output", str(loso_p),
            ]
        )
    else:
        print("[SKIP] features_norm_loso.npz sudah ada.")


def stage_baseline(force: bool = False) -> None:
    # Evaluasi 5: Baseline tangan saja + mean pooling (setara representasi baseline Ho & Santoso di protokol yang sama)
    for seed in [42] + EXTRA_SEEDS[:2]:  # 3 seed [42, 7, 123]
        rname = run_Name("B01_hands_meanpool", seed)
        cmd = [
            sys.executable, str(SCRIPT_BASE),
            "--variant", "hands",
            "--no-attention",
            "--epochs", "100",
            "--seed", str(seed),
            "--run-name", rname,
        ]
        exec_cmd(cmd, check_run_dir=rname, force=force)


def stage_multiseed(force: bool = False) -> None:
    # Evaluasi 1 & 6: Jalankan A00-A06 pada seed [42, 7, 123, 2024, 99] (seed 42 otomatis di-skip jika sudah ada)
    all_seeds = [42] + EXTRA_SEEDS
    for seed in all_seeds:
        for base_name, extra_args in M11_ABLATIONS:
            rname = run_Name(base_name, seed)
            cmd = [
                sys.executable, str(SCRIPT_MM),
                "--epochs", str(EPOCHS_M11),
                "--patience", str(PATIENCE_M11),
                "--seed", str(seed),
                "--run-name", rname,
            ] + extra_args
            exec_cmd(cmd, check_run_dir=rname, force=force)


def stage_short(force: bool = False) -> None:
    # Evaluasi 7: Padding (A00) vs Duplikasi (D01) vs Interpolasi (D02)
    variants = [
        ("D01_m11_dup", FEATURES_DIR / "features_norm_dup.npz"),
        ("D02_m11_interp", FEATURES_DIR / "features_norm_interp.npz"),
    ]
    for base_name, data_path in variants:
        for seed in SHORT_AND_REFOLD_SEEDS:
            rname = run_Name(base_name, seed)
            cmd = [
                sys.executable, str(SCRIPT_MM),
                "--data", str(data_path),
                "--epochs", str(EPOCHS_M11),
                "--patience", str(PATIENCE_M11),
                "--seed", str(seed),
                "--run-name", rname,
            ] + M11_CORE_ARGS
            exec_cmd(cmd, check_run_dir=rname, force=force)


def stage_robustness(skip_loso: bool = False, force: bool = False) -> None:
    # Evaluasi 9a: Partisi signer baru (refold7) untuk M11 dan Tanpa-Bibir
    refold_path = FEATURES_DIR / "features_norm_refold7.npz"
    for seed in SHORT_AND_REFOLD_SEEDS:
        for base_name, core_args in [
            ("A00_m11_reference@refold7", M11_CORE_ARGS),
            ("A01_m11_no_lips@refold7", NO_LIPS_CORE_ARGS),
        ]:
            rname = run_Name(base_name, seed)
            cmd = [
                sys.executable, str(SCRIPT_MM),
                "--data", str(refold_path),
                "--epochs", str(EPOCHS_M11),
                "--patience", str(PATIENCE_M11),
                "--seed", str(seed),
                "--run-name", rname,
            ] + core_args
            exec_cmd(cmd, check_run_dir=rname, force=force)

    # Evaluasi 9b: Leave-One-Signer-Out (22 fold)
    if not skip_loso:
        loso_path = FEATURES_DIR / "features_norm_loso.npz"
        rname = "A00_m11_reference@loso"
        cmd = [
            sys.executable, str(SCRIPT_MM),
            "--data", str(loso_path),
            "--epochs", str(EPOCHS_M11),
            "--patience", str(PATIENCE_M11),
            "--seed", "42",
            "--run-name", rname,
        ] + M11_CORE_ARGS
        exec_cmd(cmd, check_run_dir=rname, force=force)


def stage_report(with_mediapipe: bool = False) -> None:
    # 1. Tabel bersih khusus eksperimen final BAB 4 (Baseline, Ablasi A00-A06, Video Pendek D01-D02, Refold/LOSO)
    clean_regex = r"^(01_main_model_lengkap|02_tanpa_bibir|03_hanya_tangan|B01_|A0[0-6]_|D0[12]_)"
    exec_cmd(
        [
            sys.executable, str(SCRIPTS_DIR / "compare_runs.py"),
            "--include", clean_regex,
            "--out-dir", str(RESULTS_DIR / "analysis"),
        ]
    )
    # 2. Arsip lengkap seluruh perjalanan eksperimen (termasuk M01-M14 & T01-T05 untuk dokumentasi lampiran)
    exec_cmd(
        [
            sys.executable, str(SCRIPTS_DIR / "compare_runs.py"),
            "--out-dir", str(RESULTS_DIR / "analysis_full_history"),
        ]
    )
    # 3. Evaluasi 10: Interpretasi Attention, Gate Bibir, & Error Video
    exec_cmd(
        [
            sys.executable, str(SCRIPTS_DIR / "analyze_interpretation.py"),
            "--run-name", "A00_m11_reference",
        ]
    )
    # 4. Evaluasi 11: Efisiensi Parameter & Latensi
    eff_cmd = [sys.executable, str(SCRIPTS_DIR / "benchmark_efficiency.py")]
    if with_mediapipe:
        eff_cmd.append("--with-mediapipe")
    exec_cmd(eff_cmd)


def main() -> None:
    ap = argparse.ArgumentParser(description="Master Runner 11 Evaluasi Skripsi (M11).")
    ap.add_argument(
        "--stage",
        choices=["all", "prep", "baseline", "multiseed", "short", "robustness", "report"],
        default="all",
    )
    ap.add_argument("--skip-loso", action="store_true", help="Lewati 22-fold LOSO untuk menghemat waktu.")
    ap.add_argument("--with-mediapipe", action="store_true", help="Ukur juga latensi MediaPipe di tahap report.")
    ap.add_argument("--force", action="store_true", help="Jalankan ulang walaupun hasil run sudah ada.")
    args = ap.parse_args()

    t_start = time.time()
    if args.stage in ("all", "prep"):
        stage_prep()
    if args.stage in ("all", "baseline"):
        stage_baseline(force=args.force)
    if args.stage in ("all", "multiseed"):
        stage_multiseed(force=args.force)
    if args.stage in ("all", "short"):
        stage_short(force=args.force)
    if args.stage in ("all", "robustness"):
        stage_robustness(skip_loso=args.skip_loso, force=args.force)
    if args.stage in ("all", "report"):
        stage_report(with_mediapipe=args.with_mediapipe)

    print(f"\nSeluruh rangkaian tahap '{args.stage}' selesai dalam {(time.time() - t_start) / 60.0:.1f} menit.")


if __name__ == "__main__":
    main()
