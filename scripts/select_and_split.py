"""
Pilih video final (undersampling per kelas), buat fold per signer, dan salin ke folder terpisah.

Alur:
  1. Baca frame_index.csv (hasil frame_normalization.py)
  2. Ekstrak subject / sentence / rep dari nama file:  subject-10_sentence-9_rep-1_apa.mp4
  3. Tiap kelas dibatasi maksimal --max-per-class video, dipilih round-robin antar signer
     (seed tetap) supaya tiap signer terwakili merata
  4. Buat fold StratifiedGroupKFold dengan grup = signer (tidak ada signer di train & test sekaligus)
  5. Simpan CSV + ringkasan, lalu salin video terpilih ke --output-dir/<kelas>/<file>

Contoh:
  python select_and_split.py --dry-run          # cek dulu tanpa menyalin
  python select_and_split.py                    # salin sungguhan
  python select_and_split.py --n-folds 5 --max-per-class 110 --seed 42
"""
from __future__ import annotations

import argparse
import random
import shutil
from collections import defaultdict
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

BASE = Path(r"C:\Users\PENS\Documents\nia\skripshy")
DEFAULT_INPUT = BASE / "data" / "data fix dipakai" / "kata"
DEFAULT_INDEX = BASE / "output_frame_norm" / "frame_index.csv"
DEFAULT_OUT = BASE / "data" / "data fix dipakai" / "kata_final"

PATTERN = r"subject-(\d+)_sentence-(\d+)_rep-(\d+)_"


def select_per_class(df: pd.DataFrame, max_per_class: int, seed: int) -> pd.DataFrame:
    """Batasi tiap kelas ke max_per_class, dipilih round-robin antar signer."""
    rng = random.Random(seed)
    picked = []
    for label, g in df.groupby("label", sort=True):
        if len(g) <= max_per_class:
            picked.append(g)
            continue
        by_subj = defaultdict(list)
        for i, s in zip(g.index, g["subject"]):
            by_subj[s].append(i)
        subjects = sorted(by_subj)
        rng.shuffle(subjects)
        for s in subjects:
            rng.shuffle(by_subj[s])
        chosen = []
        while len(chosen) < max_per_class:
            progressed = False
            for s in subjects:
                if by_subj[s] and len(chosen) < max_per_class:
                    chosen.append(by_subj[s].pop())
                    progressed = True
            if not progressed:
                break
        picked.append(g.loc[chosen])
    return pd.concat(picked).sort_index()


def make_folds(df: pd.DataFrame, n_folds: int, seed: int) -> pd.DataFrame:
    df = df.copy()
    df["fold"] = -1
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for f, (_, test_idx) in enumerate(sgkf.split(df, df["label"], groups=df["subject"])):
        df.iloc[test_idx, df.columns.get_loc("fold")] = f
    return df


def summarize(before: pd.DataFrame, after: pd.DataFrame, n_folds: int) -> str:
    lines = []
    lines.append(f"Total sebelum: {len(before)} | sesudah: {len(after)} | kelas: {after['label'].nunique()} | signer: {after['subject'].nunique()}")
    cnt = after.groupby("label").size()
    lines.append(f"Video per kelas (sesudah): min={cnt.min()} maks={cnt.max()}")
    lines.append(f"%N<30 sebelum: {(before.n_frames < 30).mean():.1%} | sesudah: {(after.n_frames < 30).mean():.1%}")

    chg = []
    for lb in sorted(before["label"].unique()):
        b = (before[before.label == lb].n_frames < 30).mean()
        a = (after[after.label == lb].n_frames < 30).mean()
        if abs(a - b) > 0.1:
            chg.append(f"  {lb}: %N<30 {b:.0%} -> {a:.0%}")
    if chg:
        lines.append("Kelas dengan perubahan %N<30 > 10 poin:")
        lines += chg

    lines.append("\nRingkasan fold:")
    lines.append(f"{'fold':>4} {'video':>6} {'signer':>6} {'kelas':>6} {'%N<30':>7}")
    for f in range(n_folds):
        t = after[after.fold == f]
        lines.append(f"{f:>4} {len(t):>6} {t.subject.nunique():>6} {t.label.nunique():>6} {(t.n_frames < 30).mean():>7.1%}")

    leak = []
    for f in range(n_folds):
        test_s = set(after[after.fold == f].subject)
        train_s = set(after[after.fold != f].subject)
        if test_s & train_s:
            leak.append(f)
    lines.append("\nCek kebocoran signer (train vs test): " + ("AMAN, tidak ada tumpang tindih" if not leak else f"ADA tumpang tindih di fold {leak}"))

    small = after.groupby(["fold", "label"]).size().unstack(fill_value=0)
    lines.append(f"Video test per kelas per fold: min={small.values.min()} maks={small.values.max()}")
    if small.values.min() == 0:
        lines.append("PERINGATAN: ada kelas yang tidak muncul di test pada suatu fold.")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--index-csv", type=Path, default=DEFAULT_INDEX)
    p.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT, help="Folder 'kata' asli (sumber video).")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUT, help="Folder tujuan video terpilih.")
    p.add_argument("--max-per-class", type=int, default=110)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry-run", action="store_true", help="Hanya buat CSV & ringkasan, tidak menyalin video.")
    a = p.parse_args()

    df = pd.read_csv(a.index_csv)
    e = df["relative_path"].str.extract(PATTERN)
    if e.isna().any().any():
        bad = df.loc[e.isna().any(axis=1), "relative_path"].head(5).tolist()
        raise SystemExit(f"Nama file tidak cocok pola subject-X_sentence-Y_rep-Z_: {bad}")
    df["subject"] = e[0].astype(int)
    df["sentence"] = e[1].astype(int)
    df["rep"] = e[2].astype(int)

    sel = select_per_class(df, a.max_per_class, a.seed)
    sel = make_folds(sel, a.n_folds, a.seed)

    a.output_dir.mkdir(parents=True, exist_ok=True)
    sel.to_csv(a.output_dir / "selected_videos.csv", index=False)

    report = summarize(df, sel, a.n_folds)
    print(report)
    (a.output_dir / "ringkasan_seleksi.txt").write_text(report, encoding="utf-8")

    if a.dry_run:
        print("\n[dry-run] Video tidak disalin. Jalankan tanpa --dry-run untuk menyalin.")
        return

    copied, missing = 0, []
    sel = sel.copy()
    new_paths = []
    for _, r in sel.iterrows():
        rel_parts = PureWindowsPath(r["relative_path"]).parts
        src = a.input_dir.joinpath(*rel_parts)
        dst = a.output_dir / r["label"] / src.name
        new_paths.append(str(dst))
        if not src.exists():
            missing.append(str(src))
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copy2(src, dst)
        copied += 1

    sel["final_filepath"] = new_paths
    sel.to_csv(a.output_dir / "selected_videos.csv", index=False)
    print(f"\nDisalin: {copied}/{len(sel)} video ke {a.output_dir}")
    if missing:
        print(f"PERINGATAN: {len(missing)} video sumber tidak ditemukan, contoh: {missing[:3]}")


if __name__ == "__main__":
    main()