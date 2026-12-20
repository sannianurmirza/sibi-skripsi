"""
Evaluasi 10: Interpretasi Model Multimodal M11 (Temporal Attention, Gate Bibir, & Analisis Error Video).

Keunggulan:
  - Membaca langsung checkpoint models/fold*.pt dari folder run (default: A00_m11_reference),
    sehingga bisa mengekstrak bobot Temporal Attention (alpha_t) DAN aktivasi Gate Bibir (g_t)
    pada data test tiap fold TANPA perlu melatih ulang.
  - Menghasilkan tabel CSV & grafik PNG siap pakai untuk BAB 4:
      1. gate_per_kelas.csv & lips_gate_per_class.png   : rata-rata bukaan gate bibir per kata SIBI
      2. attention_profile.csv & attention_profile.png  : distribusi fokus temporal attention (N<30 vs N>=30)
         + verifikasi bobot attention pada frame padding = 0
      3. confusion_matrix_heatmap.png                   : visualisasi matriks konfusi 29 kelas
      4. error_videos_detail.csv                        : daftar seluruh video yang salah ditebak beserta
         path file asli, confidence, % deteksi tangan, rata-rata gate bibir, & frame puncak attention

Contoh:
  python scripts/analyze_interpretation.py --run-name A00_m11_reference
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from preprocess_features import T, load_norm
from train_multimodal_attention import (
    DEFAULT_DATA,
    DEFAULT_META,
    DEFAULT_OUT,
    MultimodalBiLSTMAttn,
    extract_hands_pose,
    extract_lips,
    prepare_fold,
    predict,
)


def load_or_extract_attn_and_gates(run_dir: Path, d: dict, cfg: dict, device: torch.device):
    use_z = not bool(cfg.get("no_z", False))
    add_vel = bool(cfg.get("add_velocity", True))
    add_hl = bool(cfg.get("add_hand_local", True))
    lips_mode = cfg.get("lips_mode", "geo")
    fusion = cfg.get("fusion", "gated")
    seed = int(cfg.get("seed", 42))
    meta_path = Path(cfg.get("meta", DEFAULT_META))

    X_hp, valid_hp = extract_hands_pose(d, use_z=use_z, add_velocity=add_vel, add_hand_local=add_hl)
    X_l, valid_l = extract_lips(d, meta_path, lips_mode=lips_mode, use_z=use_z)
    X_all = np.concatenate([X_hp, X_l], axis=-1)
    valid_all = np.concatenate([valid_hp, valid_l], axis=-1)

    hp_dim, lips_dim = X_hp.shape[-1], X_l.shape[-1]
    y = d["y"].astype(np.int64)
    n_classes = len(d["label_names"])
    lengths = d["frame_mask"].sum(1).astype(np.int64)
    folds = sorted(int(f) for f in np.unique(d["fold"]))

    records = []
    alphas_all, gates_all, idxs_all = [], [], []

    for f in folds:
        ckpt = run_dir / "models" / f"fold{f}.pt"
        if not ckpt.exists():
            raise FileNotFoundError(f"Checkpoint tidak ditemukan: {ckpt}")
        _, _, te, Xs, _ = prepare_fold(d, X_all, valid_all, f, seed, n_classes)

        model = MultimodalBiLSTMAttn(
            hp_dim=hp_dim,
            lips_dim=lips_dim,
            n_classes=n_classes,
            fusion=fusion,
            hidden=int(cfg.get("hidden", 128)),
            lips_hidden=int(cfg.get("lips_hidden", 32)),
            layers=int(cfg.get("layers", 2)),
            dropout=float(cfg.get("dropout", 0.3)),
            lips_dropout=float(cfg.get("lips_dropout", 0.5)),
            attention=not bool(cfg.get("no_attention", False)),
            use_conv=bool(cfg.get("use_conv", False)),
        ).to(device)
        state = torch.load(ckpt, map_location=device, weights_only=True)
        model.load_state_dict(state)

        X_t = torch.from_numpy(Xs.astype(np.float32)).to(device)
        L_t = torch.from_numpy(lengths).to(device)
        Y_t = torch.from_numpy(y).to(device)
        _, probs, alphas, gates = predict(model, X_t, L_t, Y_t, te, return_gate=True)

        (run_dir / "attention").mkdir(exist_ok=True)
        np.save(run_dir / "attention" / f"attn_fold{f}.npy", alphas)
        if gates is not None:
            (run_dir / "gates").mkdir(exist_ok=True)
            np.save(run_dir / "gates" / f"gate_fold{f}.npy", gates)

        preds = probs.argmax(1)
        for k, idx in enumerate(te):
            L_i = int(lengths[idx])
            al = alphas[k]
            pad_mass = float(al[L_i:].sum()) if L_i < T else 0.0
            ent = float(-(al[:L_i] * np.log(np.clip(al[:L_i], 1e-12, 1.0))).sum() / np.log(max(L_i, 2)))
            g_mean = float(gates[k, :L_i].mean()) if gates is not None else np.nan
            g_max = float(gates[k, :L_i].max()) if gates is not None else np.nan
            fm_i = d["frame_mask"][idx].astype(bool)
            lh_det = float(d["det_mask"][idx, fm_i, 0].mean())
            rh_det = float(d["det_mask"][idx, fm_i, 1].mean())
            lips_det = float(d["det_mask"][idx, fm_i, 3].mean())
            records.append(
                {
                    "idx": int(idx),
                    "file": str(d["files"][idx]),
                    "fold": int(f),
                    "subject": int(d["subject"][idx]),
                    "n_frames": int(d["n_frames"][idx]),
                    "valid_len": L_i,
                    "y_true": int(y[idx]),
                    "y_pred": int(preds[k]),
                    "correct": bool(y[idx] == preds[k]),
                    "conf": float(probs[k].max()),
                    "true_prob": float(probs[k, y[idx]]),
                    "attn_peak_frame": int(al[:L_i].argmax()),
                    "attn_peak_rel": round(float(al[:L_i].argmax() / max(L_i - 1, 1)), 3),
                    "attn_max_weight": round(float(al[:L_i].max()), 4),
                    "attn_norm_entropy": round(ent, 4),
                    "attn_padding_mass": pad_mass,
                    "gate_mean": round(g_mean, 4) if not np.isnan(g_mean) else np.nan,
                    "gate_max": round(g_max, 4) if not np.isnan(g_max) else np.nan,
                    "lh_det_rate": round(lh_det, 3),
                    "rh_det_rate": round(rh_det, 3),
                    "lips_det_rate": round(lips_det, 3),
                }
            )
        alphas_all.append(alphas)
        if gates is not None:
            gates_all.append(gates)
        idxs_all.append(te)

    df = pd.DataFrame(records)
    alphas_cat = np.concatenate(alphas_all, axis=0)
    gates_cat = np.concatenate(gates_all, axis=0) if gates_all else None
    return df, alphas_cat, gates_cat


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluasi 10: Interpretasi Attention, Gate Bibir, & Error Video.")
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--run-name", default="A00_m11_reference")
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    run_dir = args.results_dir / args.run_name
    if not run_dir.exists():
        raise SystemExit(f"Folder run tidak ditemukan: {run_dir}")

    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    data_path = args.data or Path(cfg.get("data", DEFAULT_DATA))
    d = load_norm(data_path)
    names = [str(s) for s in d["label_names"]]

    out_dir = args.out_dir or (args.results_dir / "analysis" / "interpretation")
    out_dir.mkdir(parents=True, exist_ok=True)

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )

    df, alphas, gates = load_or_extract_attn_and_gates(run_dir, d, cfg, device)
    df["true_label"] = df["y_true"].map(lambda i: names[i])
    df["pred_label"] = df["y_pred"].map(lambda i: names[i])

    # 1. Verifikasi & Profil Temporal Attention
    max_pad_mass = float(df["attn_padding_mass"].max())
    short_mask = (df["n_frames"] < 30).to_numpy()
    long_mask = ~short_mask
    t_grid = np.arange(T)

    prof_df = pd.DataFrame(
        {
            "frame": t_grid,
            "attn_mean_all": alphas.mean(0),
            "attn_mean_N>=30": alphas[long_mask].mean(0),
            "attn_mean_N<30": alphas[short_mask].mean(0),
        }
    ).round(5)
    prof_df.to_csv(out_dir / "attention_profile.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(t_grid, prof_df["attn_mean_N>=30"], marker="o", markersize=3.5, linewidth=2, label="Video N >= 30 (30 frame penuh)")
    ax.plot(t_grid, prof_df["attn_mean_N<30"], marker="s", markersize=3.5, linewidth=2, label="Video pendek N < 30 (dengan zero post-padding)")
    ax.axhline(1.0 / 30.0, linestyle="--", color="gray", linewidth=1, label="Uniform (1/30 = 0.033)")
    ax.set_xlabel("Indeks Timestep (0 - 29)")
    ax.set_ylabel("Rata-rata Bobot Temporal Attention")
    ax.set_title(f"Profil Temporal Attention ({args.run_name})")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "attention_profile.png", dpi=300)
    plt.close(fig)

    # 2. Analisis Gate Bibir per Kelas
    if gates is not None:
        gate_cls = (
            df.groupby("true_label")
            .agg(
                n_video=("idx", "size"),
                acc=("correct", lambda s: round(100 * float(s.mean()), 2)),
                gate_mean=("gate_mean", "mean"),
                gate_sd=("gate_mean", "std"),
                gate_max_mean=("gate_max", "mean"),
                attn_peak_rel_mean=("attn_peak_rel", "mean"),
            )
            .reset_index()
            .rename(columns={"true_label": "kelas"})
            .sort_values("gate_mean", ascending=False)
        )
        gate_cls.round(4).to_csv(out_dir / "gate_per_kelas.csv", index=False)

        fig, ax = plt.subplots(figsize=(8.5, 9))
        gc_sorted = gate_cls.sort_values("gate_mean", ascending=True)
        ax.barh(gc_sorted["kelas"], gc_sorted["gate_mean"], xerr=gc_sorted["gate_sd"], capsize=2, alpha=0.85)
        ax.set_xlabel("Rata-rata Aktivasi Gate Bibir g_t (0 - 1)")
        ax.set_title(f"Aktivasi Gate Bibir per Kelas Kata SIBI ({args.run_name})")
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "lips_gate_per_class.png", dpi=300)
        plt.close(fig)

    # 3. Heatmap Matriks Konfusi
    cm_path = run_dir / "confusion_matrix.csv"
    if cm_path.exists():
        cm_df = pd.read_csv(cm_path, index_col=0)
        cm = cm_df.to_numpy(dtype=float)
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0) * 100.0
        fig, ax = plt.subplots(figsize=(11, 9.5))
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=100)
        ax.set_xticks(range(len(names)))
        ax.set_yticks(range(len(names)))
        ax.set_xticklabels(names, rotation=90, fontsize=8)
        ax.set_yticklabels(names, fontsize=8)
        ax.set_xlabel("Kelas Prediksi")
        ax.set_ylabel("Kelas Sebenarnya")
        ax.set_title(f"Confusion Matrix Ternormalisasi (%) - {args.run_name}")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Recall (%)")
        fig.tight_layout()
        fig.savefig(out_dir / "confusion_matrix_heatmap.png", dpi=300)
        plt.close(fig)

    # 4. Daftar Lengkap Video Error untuk Analisis Kualitatif Video Asli
    cols = [
        "file",
        "true_label",
        "pred_label",
        "conf",
        "true_prob",
        "n_frames",
        "subject",
        "fold",
        "lh_det_rate",
        "rh_det_rate",
        "gate_mean",
        "attn_peak_frame",
        "attn_peak_rel",
    ]
    err_df = df[~df["correct"]][cols].sort_values(["true_label", "pred_label", "conf"], ascending=[True, True, False])
    err_df.to_csv(out_dir / "error_videos_detail.csv", index=False)
    df[cols + ["correct", "attn_norm_entropy"]].to_csv(out_dir / "all_videos_interpretation.csv", index=False)

    summary_interp = {
        "run": args.run_name,
        "n_videos": int(len(df)),
        "n_errors": int((~df["correct"]).sum()),
        "max_padding_attention_mass": max_pad_mass,
        "mean_attn_peak_rel_position": round(float(df["attn_peak_rel"].mean()), 4),
        "mean_attn_norm_entropy": round(float(df["attn_norm_entropy"].mean()), 4),
        "mean_lips_gate": round(float(df["gate_mean"].mean()), 4) if gates is not None else None,
        "top5_classes_by_lips_gate": (
            gate_cls.head(5)[["kelas", "gate_mean"]].to_dict(orient="records") if gates is not None else []
        ),
        "bottom5_classes_by_lips_gate": (
            gate_cls.tail(5)[["kelas", "gate_mean"]].to_dict(orient="records") if gates is not None else []
        ),
    }
    (out_dir / "interpretation_summary.json").write_text(json.dumps(summary_interp, indent=2), encoding="utf-8")

    print(f"=== Evaluasi 10 Selesai ({args.run_name}) ===")
    print(f"Total video: {len(df)} | Salah tebak: {(~df['correct']).sum()} | Massa attention di padding maks: {max_pad_mass:.2e}")
    print(f"Posisi puncak attention rata-rata (0=awal, 1=akhir): {df['attn_peak_rel'].mean():.3f}")
    if gates is not None:
        print(f"Rata-rata aktivasi gate bibir keseluruhan: {df['gate_mean'].mean():.4f}")
        print("Top 5 kelas dengan gate bibir tertinggi:")
        print(gate_cls.head(5)[["kelas", "gate_mean", "acc"]].to_string(index=False))
    print(f"Berkas & grafik tersimpan di: {out_dir}")


if __name__ == "__main__":
    main()
