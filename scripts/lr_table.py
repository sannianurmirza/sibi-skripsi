"""
Bagian A: Meringkas learning rate dan hiperparameter seluruh percobaan di results/.

Skrip ini HANYA membaca config.json dan fold_metrics.csv pada setiap subfolder
di results/ tanpa melatih model atau mengubah berkas lama.

Keluaran:
  results/analysis/lr/tabel_hiperparameter.csv
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(r"C:\Users\PENS\Documents\nia\skripshy")
DEFAULT_RESULTS = BASE / "results"
DEFAULT_OUT = DEFAULT_RESULTS / "analysis" / "lr" / "tabel_hiperparameter.csv"

HYPER_COLS = [
    "lr",
    "weight_decay",
    "epochs",
    "patience",
    "batch_size",
    "hidden",
    "layers",
    "dropout",
    "label_smoothing",
    "seed",
]


def deteksi_skrip(cfg: dict) -> tuple[str, bool]:
    """Tebak skrip training dari kunci config.json; kembalikan (nama_skrip, ragu)."""
    keys = set(cfg.keys())
    is_mm = ("lips_mode" in keys) or ("fusion" in keys) or ("hp_dim" in keys)
    is_base = ("variant" in keys) or ("det_channels" in keys) or ("smoke" in keys)
    if is_mm and not is_base:
        return "train_multimodal_attention.py", False
    if is_base and not is_mm:
        return "train_bilstm_attention.py", False
    return "tidak_diketahui (ragu)", True


def baca_ringkasan_fold_metrics(fm_path: Path) -> dict:
    """Ambil rata-rata & rentang best_epoch serta val_f1 (subset 'semua') dari fold_metrics.csv."""
    if not fm_path.exists():
        return {
            "n_fold": np.nan,
            "best_epoch_mean": np.nan,
            "best_epoch_min": np.nan,
            "best_epoch_max": np.nan,
            "best_epoch_rentang": "tidak ada fold_metrics",
            "val_f1_mean": np.nan,
        }
    df = pd.read_csv(fm_path)
    if "subset" in df.columns:
        sub = df[df["subset"] == "semua"]
        if len(sub) > 0:
            df = sub
    if "best_epoch" not in df.columns or df["best_epoch"].dropna().empty:
        return {
            "n_fold": int(df["fold"].nunique()) if "fold" in df.columns else len(df),
            "best_epoch_mean": np.nan,
            "best_epoch_min": np.nan,
            "best_epoch_max": np.nan,
            "best_epoch_rentang": "tidak ada kolom best_epoch",
            "val_f1_mean": float(df["val_f1"].mean()) if "val_f1" in df.columns else np.nan,
        }
    be = df["best_epoch"].dropna().astype(int)
    bmin, bmax = int(be.min()), int(be.max())
    return {
        "n_fold": int(len(be)),
        "best_epoch_mean": round(float(be.mean()), 2),
        "best_epoch_min": bmin,
        "best_epoch_max": bmax,
        "best_epoch_rentang": f"{bmin}-{bmax}",
        "val_f1_mean": round(float(df["val_f1"].dropna().mean()), 4) if "val_f1" in df.columns else np.nan,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Buat tabel hiperparameter & LR dari seluruh results/.")
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    subdirs = sorted([p for p in args.results_dir.iterdir() if p.is_dir()], key=lambda p: p.name.lower())
    rows = []
    tanpa_config = []
    ragu_skrip = []

    for d in subdirs:
        cfg_path = d / "config.json"
        if not cfg_path.exists():
            tanpa_config.append(d.name)
            rows.append(
                {
                    "run": d.name,
                    "status_config": "tidak ada config",
                    "skrip": "tidak ada config",
                    **{c: np.nan for c in HYPER_COLS},
                    "n_fold": np.nan,
                    "best_epoch_mean": np.nan,
                    "best_epoch_min": np.nan,
                    "best_epoch_max": np.nan,
                    "best_epoch_rentang": "",
                    "val_f1_mean": np.nan,
                }
            )
            continue

        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        skrip, ragu = deteksi_skrip(cfg)
        if ragu:
            ragu_skrip.append(d.name)
        fm_info = baca_ringkasan_fold_metrics(d / "fold_metrics.csv")

        row = {
            "run": d.name,
            "status_config": "ada",
            "skrip": skrip,
        }
        for col in HYPER_COLS:
            row[col] = cfg.get(col, np.nan)
        row.update(fm_info)
        rows.append(row)

    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    df_cfg = df[df["status_config"] == "ada"].copy()
    print(f"=== RINGKASAN HIPERPARAMETER ({args.results_dir}) ===")
    print(f"Total subfolder di results/ : {len(subdirs)}")
    print(f"Run DENGAN config.json      : {len(df_cfg)}")
    print(f"Folder TANPA config.json    : {len(tanpa_config)} -> {tanpa_config}")
    if ragu_skrip:
        print(f"PERINGATAN skrip ragu       : {ragu_skrip}")
    else:
        print("Deteksi skrip               : semua jelas (0 ragu)")
        for sk, cnt in df_cfg["skrip"].value_counts().items():
            print(f"  - {sk}: {cnt} run")

    # Cek kolom mana yang nilainya berbeda vs konstan antar run ber-config
    print("\n=== STATUS VARIASI HIPERPARAMETER ANTAR RUN (dengan config.json) ===")
    berbeda, konstan = [], []
    for col in HYPER_COLS:
        vals = df_cfg[col].dropna().tolist()
        uniq = sorted(set(vals))
        status = "BERBEDA" if len(uniq) > 1 else "KONSTAN"
        if len(uniq) > 1:
            berbeda.append(col)
        else:
            konstan.append(col)
        print(f"  {col:<16} [{status:<7}] nilai unik ({len(uniq)}): {uniq}")

    print(f"\nKolom BERBEDA : {berbeda}")
    print(f"Kolom KONSTAN : {konstan}")

    # Daftar run yang lr-nya bukan nilai mayoritas
    lr_vals = df_cfg["lr"].dropna().tolist()
    if lr_vals:
        lr_mode, lr_mode_cnt = Counter(lr_vals).most_common(1)[0]
        non_mode = df_cfg[df_cfg["lr"] != lr_mode][["run", "lr", "skrip"]]
        print(f"\nNilai LR mayoritas : {lr_mode} ({lr_mode_cnt}/{len(df_cfg)} run)")
        if len(non_mode) == 0:
            print("Run dengan LR bukan mayoritas : TIDAK ADA (semua run memakai LR yang sama)")
        else:
            print(f"Run dengan LR bukan mayoritas ({len(non_mode)}):")
            print(non_mode.to_string(index=False))

    # Ringkasan best_epoch per kelompok skrip / konfigurasi utama
    print("\n=== RINGKASAN best_epoch PER SKRIP ===")
    for sk, grp in df_cfg.groupby("skrip"):
        be_m = grp["best_epoch_mean"].dropna()
        print(
            f"  {sk:<32} | n={len(grp):>2} | mean(best_epoch_mean)={be_m.mean():.1f} "
            f"| min_epoch={int(grp['best_epoch_min'].min())} | max_epoch={int(grp['best_epoch_max'].max())}"
        )

    print("\n=== RINGKASAN best_epoch PER KONFIGURASI UTAMA ===")
    # Tampilkan beberapa run kunci (baseline, Mxx, Axx seed 42, Dxx)
    kunci = [
        "01_main_model_lengkap",
        "02_tanpa_bibir",
        "03_hanya_tangan",
        "05_tanpa_attention",
        "B01_hands_meanpool",
        "M01_hpl_geo_concat",
        "M06_hpl_geo_gated_vel",
        "M11_m06_handlocal",
        "M14_m06_handlocal_aug_conv",
        "A00_m11_reference",
        "A01_m11_no_lips",
        "A02_m11_no_attention",
        "A03_m11_no_hand_local",
        "A04_m11_no_velocity",
        "A05_m11_concat_no_gate",
        "A06_m11_no_modality_dropout",
        "D01_m11_dup",
        "D02_m11_interp",
    ]
    sub_k = df_cfg[df_cfg["run"].isin(kunci)][
        ["run", "lr", "epochs", "dropout", "label_smoothing", "best_epoch_mean", "best_epoch_rentang", "val_f1_mean"]
    ]
    print(sub_k.to_string(index=False))
    print(f"\nTersimpan di: {args.out}")


if __name__ == "__main__":
    main()
