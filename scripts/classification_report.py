"""
Classification Report lengkap (Precision, Recall, F1-Score, Support) untuk setiap run.

Membaca results/<run>/predictions.csv (berisi seluruh 3.104 video karena tiap video
tepat satu kali menjadi data test pada 5-fold signer-independent).

Untuk grup multi-seed (mis. A00_m11_reference + _s7 + _s123 + _s2024 + _s99), skrip ini
menggabungkan seluruh prediksi antar-seed menjadi SATU laporan dengan support per kelas
= n_video x n_seed (skala tetap, metrik setara dengan gabungan). Selain itu juga
menampilkan rentang antar-seed per kelas supaya Anda bisa menulis mean ± SD di Bab 4.

Contoh:
  python scripts/classification_report.py                      # A00_m11_reference (grup)
  python scripts/classification_report.py --run-name A01_m11_no_lips
  python scripts/classification_report.py --seeds-alone        # laporan per-seed, tanpa penggabungan
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, classification_report, f1_score, precision_score, recall_score

BASE = Path(r"C:\Users\PENS\Documents\nia\skripshy")
DEFAULT_RESULTS = BASE / "results"
DEFAULT_LABEL_SOURCE = [Path(r"C:\Users\PENS\Documents\nia\skripshy\features\features_norm.npz")]

SEED_SUFFIX = re.compile(r"_s\d+$")


def load_label_names(results_dir: Path, first_pred: pd.DataFrame) -> list[str]:
    for p in first_pred.get("label_source", []):
        if p.exists():
            try:
                d = np.load(p, allow_pickle=True)
                if "label_names" in d.files:
                    return [str(s) for s in d["label_names"]]
            except Exception:
                pass
    pc = results_dir / "analysis" / "per_kelas_A00_m11_reference.csv"
    if pc.exists():
        return pd.read_csv(pc)["kelas"].astype(str).tolist()
    C = int(max(first_pred["y_true"].max(), first_pred["y_pred"].max())) + 1
    return [f"kelas{i}" for i in range(C)]


def find_group_runs(results_dir: Path, base_name: str) -> list[Path]:
    """Kumpulkan folder: <base> (seed bawaan config.json/42) plus semua <base>_s<seed>."""
    seedless = base_name if not SEED_SUFFIX.search(base_name) else base_name
    runs = []
    for p in sorted(results_dir.iterdir()):
        if not p.is_dir() or not (p / "predictions.csv").exists():
            continue
        group = SEED_SUFFIX.sub("", p.name)
        if group == seedless:
            runs.append(p)
    return runs


def per_class_metrics(yt, yp, n_classes, labels) -> pd.DataFrame:
    rows = []
    for c in range(n_classes):
        mask_true = yt == c
        mask_pred = yp == c
        tp = int((mask_true & mask_pred).sum())
        fp = int((~mask_true & mask_pred).sum())
        fn = int((mask_true & ~mask_pred).sum())
        tn = int(len(yt)) - tp - fp - fn
        support = int(mask_true.sum())
        predicted = int(mask_pred.sum())
        precision = tp / (tp + fp) if (tp + fp) > 0 else np.nan
        recall = tp / (tp + fn) if (tp + fn) > 0 else np.nan
        f1 = (2 * precision * recall / (precision + recall)) if (precision and recall and not np.isnan(precision) and not np.isnan(recall)) else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else np.nan
        rows.append(
            {
                "kelas": labels[c],
                "support": support,
                "prediksi": predicted,
                "TP": tp,
                "FP": fp,
                "FN": fn,
                "TN": tn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "specificity": spec,
            }
        )
    return pd.DataFrame(rows)


def summary_metrics(yt, yp, n_classes) -> dict:
    micro_p = precision_score(yt, yp, average="micro", zero_division=0)
    macro_p = precision_score(yt, yp, average="macro", labels=range(n_classes), zero_division=0)
    weighted_p = precision_score(yt, yp, average="weighted", zero_division=0)
    macro_r = recall_score(yt, yp, average="macro", labels=range(n_classes), zero_division=0)
    weighted_r = recall_score(yt, yp, average="weighted", zero_division=0)
    macro_f1 = f1_score(yt, yp, average="macro", labels=range(n_classes), zero_division=0)
    weighted_f1 = f1_score(yt, yp, average="weighted", zero_division=0)
    acc = float((yt == yp).mean())
    return {
        "accuracy": acc,
        "balanced_accuracy": macro_r,  # untuk multikelas single-label: macro recall = balanced accuracy
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "weighted_precision": weighted_p,
        "weighted_recall": weighted_r,
        "weighted_f1": weighted_f1,
        "micro_precision": micro_p,  # micro-P = micro-R = acc untuk multikelas single-label
        "micro_recall": micro_p,
        "micro_f1": micro_p,
    }


def seed_spread(runs: list[Path], n_classes: int, labels: list[str]) -> pd.DataFrame:
    per_seed = []
    for p in runs:
        pr = pd.read_csv(p / "predictions.csv")
        df = per_class_metrics(pr["y_true"].to_numpy(), pr["y_pred"].to_numpy(), n_classes, labels)
        per_seed.append((p.name, df.set_index("kelas")))
    stacked = {
        col: np.stack([df[col].reindex(labels).to_numpy(float) for _, df in per_seed])
        for col in ["precision", "recall", "f1", "support", "prediksi"]
    }
    out = pd.DataFrame({"kelas": labels})
    for col in ["precision", "recall", "f1"]:
        out[f"{col}_mean"] = stacked[col].mean(axis=0)
        out[f"{col}_sd"] = stacked[col].std(axis=0, ddof=1) if stacked[col].shape[0] > 1 else np.nan
        out[f"{col}_min"] = stacked[col].min(axis=0)
        out[f"{col}_max"] = stacked[col].max(axis=0)
    out["support"] = int(stacked["support"].mean(axis=0)[0]) if per_seed else 0
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="A00_m11_reference", help="Nama run/grup (akhiran _s<seed> otomatis dikumpulkan).")
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--seeds-alone", action="store_true", help="Hanya laporan gabungan antar-seed (default). Nonaktif = tetap.")
    ap.add_argument("--digits", type=int, default=4)
    args = ap.parse_args()

    runs = find_group_runs(args.results_dir, args.run_name)
    if not runs:
        raise SystemExit(f"Tidak ada predictions.csv untuk grup '{args.run_name}' di {args.results_dir}")

    dfs = [pd.read_csv(p / "predictions.csv") for p in runs]
    combined = pd.concat(dfs, ignore_index=True)
    C = int(max(combined["y_true"].max(), combined["y_pred"].max())) + 1
    labels = load_label_names(args.results_dir, {"label_source": DEFAULT_LABEL_SOURCE})
    if len(labels) != C:
        labels = [f"kelas{i}" for i in range(C)]

    out_dir = args.out_dir or (args.results_dir / "classification_report")
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.run_name.replace("@", "_")

    # 1. Laporan per-seed (dipool = gabungan antar fold) -> simpan CSV + teks sk-learn
    seed_text_blocks = []
    for p, df in zip(runs, dfs):
        rep = classification_report(df["y_true"], df["y_pred"], labels=list(range(C)), target_names=labels, digits=args.digits, zero_division=0)
        seed_text_blocks.append(f"\n########## {p.name} ##########\n{rep}")
        per_class_metrics(df["y_true"].to_numpy(), df["y_pred"].to_numpy(), C, labels).to_csv(
            out_dir / f"per_class_{stem}__{p.name}.csv", index=False
        )

    # 2. Laporan gabungan antar-seed (1 angka utama untuk tabel Bab 4)
    rep_comb = classification_report(
        combined["y_true"], combined["y_pred"], labels=list(range(C)), target_names=labels,
        digits=args.digits, zero_division=0,
    )
    (out_dir / f"classification_report_{stem}_pooled.txt").write_text(
        "\n".join(seed_text_blocks)
        + f"\n\n########## GABUNGAN {stem} ({len(runs)} seed x 5 fold, "
        + f"support per kelas x{len(runs)}) ##########\n{rep_comb}",
        encoding="utf-8",
    )

    pcl = per_class_metrics(combined["y_true"].to_numpy(), combined["y_pred"].to_numpy(), C, labels)
    pcl.round(args.digits + 2).to_csv(out_dir / f"classification_report_{stem}_pooled.csv", index=False)

    # 3. Selisih antar-seed (mean ± SD antar-seed, per kelas)
    ss = seed_spread(runs, C, labels)
    ss.round(args.digits + 2).to_csv(out_dir / f"classification_report_{stem}_seed_spread.csv", index=False)

    # 4. Baris ringkasan macro/weighted/micro -> sklearn
    per_seed_rows = []
    for p, df in zip(runs, dfs):
        s = summary_metrics(df["y_true"].to_numpy(), df["y_pred"].to_numpy(), C)
        s["run"] = p.name
        per_seed_rows.append(s)
    pool = summary_metrics(combined["y_true"].to_numpy(), combined["y_pred"].to_numpy(), C)
    pool_df = pd.DataFrame(per_seed_rows)

    mean_row = {"run": f"GABUNGAN {len(runs)} seed (mean)"}
    for k in list(pool):
        if k == "run":
            continue
        mean_row[k] = pool_df[k].mean()
    sd_row = {"run": f"GABUNGAN {len(runs)} seed (SD)"}
    for k in list(pool):
        if k == "run":
            continue
        sd_row[k] = pool_df[k].std(ddof=1)
    pool_df = pd.concat([pool_df, pd.DataFrame([mean_row, sd_row])], ignore_index=True)
    pool_df.round(args.digits + 2).to_csv(out_dir / f"summary_avg_{stem}.csv", index=False)

    print("\n".join(seed_text_blocks[-1:]))
    print(f"\n########## GABUNGAN {stem} ({len(runs)} seed x 5 fold) ##########\n{rep_comb}")
    print("\n=== RINGKASAN METRIK (pooled) ===")
    print({k: round(v, 4) for k, v in pool.items()})
    print("\n=== RINGKASAN ANTAR-SEED (mean / SD) ===")
    print(pool_df.set_index("run").round(4).to_string())
    print(f"\nSemua berkas tersimpan di: {out_dir}")


if __name__ == "__main__":
    main()
