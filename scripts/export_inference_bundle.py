"""
Ekspor paket inferensi mandiri (model bundle) untuk model terbaik SIBI,
beserta verifikasi 100% kecocokan prediksi terhadap predictions.csv hasil training.

Bundle mencakup:
  - config arsitektur & preprocessing (short_mode: 'duplicate' atau 'pad')
  - label_names (29 kata) & lips_indices (40 titik)
  - metrik evaluasi dari summary.json
  - 5 fold: mean, std Z-score (dihitung persis seperti prepare_fold), dan state_dict bobot

Jalankan:
  .\.venv\Scripts\python.exe scripts/export_inference_bundle.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

BASE = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = BASE / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from preprocess_features import load_norm, standardize
from train_bilstm_attention import split_train_val
from train_multimodal_attention import (
    MultimodalBiLSTMAttn,
    extract_hands_pose,
    extract_lips,
    predict,
)

DEFAULT_MODELS = [
    # --- KATA SIBI (29 Kelas) ---
    {
        "key": "d01_dup",
        "task": "kata",
        "results_root": "results",
        "run_path": "D01_m11_dup_s2024",
        "run_name": "D01_m11_dup_s2024",
        "display_name": "M11 + Duplicate (D01_s2024)",
        "short_desc": "Baseline terbaik — video pendek N<30 diperpanjang dengan duplikasi merata",
        "short_mode": "duplicate",
    },
    {
        "key": "a00_pad",
        "task": "kata",
        "results_root": "results",
        "run_path": "A00_m11_reference_s7",
        "run_name": "A00_m11_reference_s7",
        "display_name": "M11 Referensi + Zero-Pad (A00_s7)",
        "short_desc": "Model referensi utama — video pendek N<30 menggunakan zero post-padding",
        "short_mode": "pad",
    },
    {
        "key": "d01_aug",
        "task": "kata",
        "results_root": "results",
        "run_path": "hp_tuning_d01_dup/D_HP07_aug_ringan",
        "run_name": "D_HP07_aug_ringan",
        "display_name": "M11 + Dup + Aug Ringan (D_HP07)",
        "short_desc": "Augmentasi noise 0.015 + scale 0.04 (bs=64) — unggul N<30 (94.85%) & SD rendah",
        "short_mode": "duplicate",
    },
    {
        "key": "d01_aug_reg",
        "task": "kata",
        "results_root": "results",
        "run_path": "hp_tuning_d01_dup/D_HP08_aug_reg",
        "run_name": "D_HP08_aug_reg",
        "display_name": "M11 + Dup + Aug & Reg (D_HP08)",
        "short_desc": "Augmentasi ringan + dropout 0.35 + wd 3e-4 (bs=64) — test tertinggi tuning",
        "short_mode": "duplicate",
    },
    {
        "key": "kata_d01_ang_rot15",
        "task": "kata",
        "results_root": "results",
        "run_path": "D01_kata_ang_rot15_s2024",
        "run_name": "D01_kata_ang_rot15_s2024",
        "display_name": "Kata M11 + Dup + Angles + Rot15 (s2024)",
        "short_desc": "Model D Kata terbaik 5-seed (Sudut 3D + Rotasi ±15°) — Pooled Acc 97.45%, Mean 5-seed 96.86%, Gap 2.71 pp",
        "short_mode": "duplicate",
    },
    # --- IMBUHAN / AFFIX SIBI (18 Kelas, 3.946 video penuh + trim awalan/akhiran) ---
    {
        "key": "affix_d01_dup",
        "task": "affix",
        "results_root": "results_affix",
        "run_path": "D01_affix_m11_dup_s999",
        "run_name": "D01_affix_m11_dup_s999",
        "display_name": "Affix M11 + Duplicate (D01_s999)",
        "short_desc": "Model Affix terbaik (3.946 video trimmed, sama dgn D01 Kata) — Pooled Acc 86.26%",
        "short_mode": "duplicate",
    },
    {
        "key": "affix_a00_pad",
        "task": "affix",
        "results_root": "results_affix",
        "run_path": "A00_affix_m11_pad_s7",
        "run_name": "A00_affix_m11_pad_s7",
        "display_name": "Affix M11 + Zero-Pad (A00_s7)",
        "short_desc": "Pembanding Zero-Pad terbaik Affix (3.946 video trimmed) — Pooled Acc 85.68%",
        "short_mode": "pad",
    },
    {
        "key": "affix_d01_ang",
        "task": "affix",
        "results_root": "results_affix",
        "run_path": "D01_affix_ang_s999",
        "run_name": "D01_affix_ang_s999",
        "display_name": "Affix M11 + Dup + HandAngles 3D",
        "short_desc": "Solusi 1 (+68 fitur sudut sendi & jarak 3D invarian rotasi) — Pooled Acc 88.37%",
        "short_mode": "duplicate",
    },
    {
        "key": "affix_d01_ang_rot15",
        "task": "affix",
        "results_root": "results_affix",
        "run_path": "D01_affix_ang_rot15_s7",
        "run_name": "D01_affix_ang_rot15_s7",
        "display_name": "Affix M11 + Dup + Angles + Rot15 (s7)",
        "short_desc": "Model Affix terbaik 5-seed (Sudut 3D + Rotasi ±15°) — Pooled Acc 90.14%, Mean 5-seed 88.92%",
        "short_mode": "duplicate",
    },
    {
        "key": "affix_af03_conv",
        "task": "affix",
        "results_root": "results_affix",
        "run_path": "eksperimen_peningkatan/AF03_conv1d",
        "run_name": "AF03_conv1d",
        "display_name": "Affix M11 + Dup + Conv1D (AF03)",
        "short_desc": "Residual Conv1D (k=3) — Val Loss terbaik (0.445) & Fold 3 tertinggi (83.70%)",
        "short_mode": "duplicate",
    },
    {
        "key": "affix_af05_reg",
        "task": "affix",
        "results_root": "results_affix",
        "run_path": "eksperimen_peningkatan/AF05_reg_strong",
        "run_name": "AF05_reg_strong",
        "display_name": "Affix M11 + Dup + Reg Kuat (AF05)",
        "short_desc": "Regularisasi dropout 0.40 + wd 5e-4 + bs=64 — Val F1 89.71%",
        "short_mode": "duplicate",
    },
    # --- ALPHABET SIBI (26 Kelas: a-z, 5.624 video penuh + trim awalan/akhiran) ---
    {
        "key": "alphabet_d01_dup",
        "task": "alphabet",
        "results_root": "results_alphabet",
        "run_path": "D01_alphabet_m11_dup_s2024",
        "run_name": "D01_alphabet_m11_dup_s2024",
        "display_name": "Alphabet M11 + Duplicate (D01_s2024)",
        "short_desc": "Model Alphabet terbaik (5.624 video trimmed, sama dgn D01 Kata) — Pooled Acc 93.62%",
        "short_mode": "duplicate",
    },
    {
        "key": "alphabet_a00_pad",
        "task": "alphabet",
        "results_root": "results_alphabet",
        "run_path": "A00_alphabet_m11_pad_s123",
        "run_name": "A00_alphabet_m11_pad_s123",
        "display_name": "Alphabet M11 + Zero-Pad (A00_s123)",
        "short_desc": "Pembanding Zero-Pad terbaik Alphabet (5.624 video trimmed) — Pooled Acc 93.51%",
        "short_mode": "pad",
    },
    {
        "key": "alphabet_d01_ang",
        "task": "alphabet",
        "results_root": "results_alphabet",
        "run_path": "D01_alphabet_ang_s2024",
        "run_name": "D01_alphabet_ang_s2024",
        "display_name": "Alphabet M11 + Dup + HandAngles 3D",
        "short_desc": "Solusi 1 (+68 fitur sudut sendi & jarak 3D invarian rotasi) — Pooled Acc 94.36%",
        "short_mode": "duplicate",
    },
    {
        "key": "alphabet_d01_ang_rot15",
        "task": "alphabet",
        "results_root": "results_alphabet",
        "run_path": "D01_alphabet_ang_rot15_s999",
        "run_name": "D01_alphabet_ang_rot15_s999",
        "display_name": "Alphabet M11 + Dup + Angles + Rot15 (s999)",
        "short_desc": "Model Alphabet terbaik 5-seed (Sudut 3D + Rotasi ±15°) — Pooled Acc 96.87%, Mean 5-seed 95.66%",
        "short_mode": "duplicate",
    },
    # --- NUMBER SIBI (41 Kelas, 8.359 video penuh + trim awalan/akhiran) ---
    {
        "key": "number_d01_dup",
        "task": "number",
        "results_root": "results_number",
        "run_path": "D01_number_m11_dup_s999",
        "run_name": "D01_number_m11_dup_s999",
        "display_name": "Number M11 + Duplicate (D01_s999)",
        "short_desc": "Model Number terbaik (8.359 video trimmed, menang 5/5 seed) — Pooled Acc 95.12%",
        "short_mode": "duplicate",
    },
    {
        "key": "number_a00_pad",
        "task": "number",
        "results_root": "results_number",
        "run_path": "A00_number_m11_pad_s999",
        "run_name": "A00_number_m11_pad_s999",
        "display_name": "Number M11 + Zero-Pad (A00_s999)",
        "short_desc": "Pembanding Zero-Pad terbaik Number (8.359 video trimmed) — Pooled Acc 94.96%",
        "short_mode": "pad",
    },
    {
        "key": "number_d01_ang_rot15",
        "task": "number",
        "results_root": "results_number",
        "run_path": "D01_number_ang_rot15_s42",
        "run_name": "D01_number_ang_rot15_s42",
        "display_name": "Number M11 + Dup + Angles + Rot15 (s42)",
        "short_desc": "Model D Number terbaik 5-seed (Sudut 3D + Rotasi ±15°) — Pooled Acc 96.49%, Mean 5-seed 96.09%, Gap 2.77 pp",
        "short_mode": "duplicate",
    },
]


def _resolve_path(p_str: str) -> Path:
    p = Path(p_str)
    return p if p.is_absolute() else (BASE / p)


def export_run(spec: dict, out_dir: Path, device: torch.device) -> Path:
    results_root = spec.get("results_root", "results")
    run_dir = BASE / results_root / spec.get("run_path", spec["run_name"])
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    pred_df = pd.read_csv(run_dir / "predictions.csv")

    data_path = _resolve_path(cfg["data"])
    meta_path = _resolve_path(cfg["meta"])
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    print(f"\n=== Mengekspor {spec['run_name']} ({spec['short_mode']}) ===")
    print(f"Data : {data_path.name}")

    d = load_norm(data_path)
    use_z = not cfg.get("no_z", False)
    y = d["y"].astype(np.int64)
    names = [str(s) for s in d["label_names"]]
    n_classes = len(names)
    lengths = d["frame_mask"].sum(1).astype(np.int64)
    fold_arr = d["fold"]
    subject_arr = d["subject"]
    seed = int(cfg.get("seed", 42))

    X_hp, valid_hp = extract_hands_pose(
        d,
        use_z=use_z,
        add_velocity=bool(cfg.get("add_velocity", False)),
        add_hand_local=bool(cfg.get("add_hand_local", False)),
        add_hand_angles=bool(cfg.get("add_hand_angles", False)),
    )
    X_l, valid_l = extract_lips(
        d,
        meta_path,
        lips_mode=cfg.get("lips_mode", "geo"),
        use_z=use_z,
    )
    X_all = np.concatenate([X_hp, X_l], axis=-1)
    valid_all = np.concatenate([valid_hp, valid_l], axis=-1)
    hp_dim = int(X_hp.shape[-1])
    lips_dim = int(X_l.shape[-1])

    assert hp_dim == int(cfg["hp_dim"]), f"hp_dim mismatch: {hp_dim} vs {cfg['hp_dim']}"
    assert lips_dim == int(cfg["lips_dim"]), f"lips_dim mismatch: {lips_dim} vs {cfg['lips_dim']}"

    folds_data = []
    total_checked = 0
    total_matched = 0
    max_conf_diff = 0.0

    for f in sorted(int(v) for v in np.unique(fold_arr)):
        te = np.where(fold_arr == f)[0]
        rest = np.where(fold_arr != f)[0]
        tr, va = split_train_val(rest, y, subject_arr, seed + int(f))
        tr_mask = np.zeros(len(y), dtype=bool)
        tr_mask[tr] = True
        Xs, mean, std = standardize(X_all, valid_all, tr_mask)

        ckpt_path = run_dir / "models" / f"fold{f}.pt"
        state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)

        model = MultimodalBiLSTMAttn(
            hp_dim=hp_dim,
            lips_dim=lips_dim,
            n_classes=n_classes,
            fusion=cfg["fusion"],
            hidden=int(cfg["hidden"]),
            lips_hidden=int(cfg["lips_hidden"]),
            layers=int(cfg["layers"]),
            dropout=float(cfg["dropout"]),
            lips_dropout=float(cfg["lips_dropout"]),
            attention=not bool(cfg.get("no_attention", False)),
            use_conv=bool(cfg.get("use_conv", False)),
        ).to(device)
        model.load_state_dict(state_dict)
        model.eval()

        X_t = torch.from_numpy(Xs.astype(np.float32)).to(device)
        L_t = torch.from_numpy(lengths).to(device)
        Y_t = torch.from_numpy(y).to(device)
        _, probs, _ = predict(model, X_t, L_t, Y_t, te)
        preds = probs.argmax(1)
        confs = probs.max(1)

        # Verifikasi terhadap predictions.csv
        sub_df = pred_df[pred_df["fold"] == f].reset_index(drop=True)
        assert len(sub_df) == len(te), f"Fold {f} len mismatch"
        matched = int((preds == sub_df["y_pred"].to_numpy()).sum())
        conf_diff = float(np.max(np.abs(confs - sub_df["conf"].to_numpy())))
        total_checked += len(te)
        total_matched += matched
        max_conf_diff = max(max_conf_diff, conf_diff)
        print(f"  Fold {f}: match {matched}/{len(te)} | max |conf diff| = {conf_diff:.2e}")

        folds_data.append(
            {
                "fold": f,
                "mean": mean.astype(np.float32),
                "std": std.astype(np.float32),
                "state_dict": state_dict,
            }
        )

    assert total_matched == total_checked, (
        f"Verifikasi gagal untuk {spec['run_name']}: {total_matched}/{total_checked}"
    )
    print(f"  VERIFIKASI OK: {total_matched}/{total_checked} (100.00%), max diff = {max_conf_diff:.2e}")

    bundle = {
        "model_key": spec["key"],
        "task": spec.get("task", "kata"),
        "run_name": spec["run_name"],
        "display_name": spec["display_name"],
        "short_desc": spec["short_desc"],
        "short_mode": spec["short_mode"],
        "label_names": names,
        "lips_indices": [int(i) for i in meta["lips_indices"]],
        "metrics": {
            "pooled_acc": round(float(summary["semua"]["pooled"]["acc"]) * 100, 2),
            "pooled_f1": round(float(summary["semua"]["pooled"]["macro_f1"]) * 100, 2),
            "mean_acc": round(float(summary["semua"]["acc_mean"]) * 100, 2),
            "mean_f1": round(float(summary["semua"]["f1_mean"]) * 100, 2),
            "short_acc": round(float(summary["N<30"]["pooled"]["acc"]) * 100, 2),
            "long_acc": round(float(summary["N>=30"]["pooled"]["acc"]) * 100, 2),
        },
        "config": {
            "hp_dim": hp_dim,
            "lips_dim": lips_dim,
            "total_dim": hp_dim + lips_dim,
            "n_classes": n_classes,
            "fusion": cfg["fusion"],
            "hidden": int(cfg["hidden"]),
            "lips_hidden": int(cfg["lips_hidden"]),
            "layers": int(cfg["layers"]),
            "dropout": float(cfg["dropout"]),
            "lips_dropout": float(cfg["lips_dropout"]),
            "no_attention": bool(cfg.get("no_attention", False)),
            "use_conv": bool(cfg.get("use_conv", False)),
            "lips_mode": cfg.get("lips_mode", "geo"),
            "no_z": bool(cfg.get("no_z", False)),
            "add_velocity": bool(cfg.get("add_velocity", False)),
            "add_hand_local": bool(cfg.get("add_hand_local", False)),
            "add_hand_angles": bool(cfg.get("add_hand_angles", False)),
        },
        "folds": folds_data,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{spec['key']}_bundle.pt"
    torch.save(bundle, out_path)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"  Tersimpan -> {out_path} ({size_mb:.2f} MB)")
    return out_path


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device verifikasi: {device}")
    out_dir = BASE / "web" / "artifacts"
    only = set(sys.argv[1:]) if len(sys.argv) > 1 else None
    for spec in DEFAULT_MODELS:
        if only is not None and spec["key"] not in only:
            continue
        export_run(spec, out_dir, device)
    print("\nSemua bundle terpilih berhasil diekspor dan terverifikasi 100%.")


if __name__ == "__main__":
    main()
