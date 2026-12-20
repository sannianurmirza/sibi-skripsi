"""
Training BiLSTM + Temporal Attention (PyTorch) untuk klasifikasi kata SIBI.

Data  : features/features_norm.npz (hasil preprocess_features.py), fold per signer sudah ada di berkas.
Alur per fold (fold f = test):
  - sisa fold -> dipecah per signer menjadi train (±80%) dan validasi (±20%) untuk early stopping
  - standardisasi: mean/std HANYA dari train, titik valid saja; padding/titik hilang tetap 0
  - BiLSTM memakai pack_padded_sequence (panjang asli dari frame_mask), attention memakai mask (-inf pada padding)
  - model terbaik (macro-F1 validasi) diuji SEKALI pada fold test

Output di --out-dir/<run-name>/:
  config.json, fold_metrics.csv, predictions.csv, per_class.csv, confusion_matrix.csv, summary.json,
  models/fold{f}.pt, attention/attn_fold{f}.npy (opsional)

Contoh:
  python train_bilstm_attention.py --check-data                         # cek data/split tanpa training
  python train_bilstm_attention.py --smoke                              # uji alur dengan data sintetis (cepat)
  python train_bilstm_attention.py --folds 0 --epochs 5                 # uji 1 fold singkat
  python train_bilstm_attention.py                                      # 5 fold penuh (default)
  python train_bilstm_attention.py --variant hands --no-attention       # baseline: tangan saja + mean pooling
  python train_bilstm_attention.py --variant hands_pose_lips --no-z --det-channels --seed 7
"""
from __future__ import annotations

import argparse
import copy
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold

from preprocess_features import VARIANTS, load_norm, select_features, standardize

try:
    import torch
    import torch.nn as nn

    HAS_TORCH = True
except ImportError:  # --check-data tetap bisa jalan tanpa torch
    torch = None
    nn = None
    HAS_TORCH = False

BASE = Path(r"C:\Users\PENS\Documents\nia\skripshy")
DEFAULT_DATA = BASE / "features" / "features_norm.npz"
DEFAULT_OUT = BASE / "results"


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
if HAS_TORCH:

    class BiLSTMAttn(nn.Module):
        def __init__(self, in_dim, n_classes, hidden=128, layers=2, dropout=0.3, attention=True):
            super().__init__()
            self.lstm = nn.LSTM(in_dim, hidden, num_layers=layers, batch_first=True, bidirectional=True,
                                dropout=dropout if layers > 1 else 0.0)
            d = hidden * 2
            self.attention = attention
            if attention:
                self.att_w = nn.Linear(d, d)
                self.att_v = nn.Linear(d, 1, bias=False)
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, 256), nn.ReLU(),
                                      nn.Dropout(dropout), nn.Linear(256, n_classes))

        def forward(self, x, lengths):
            B, T, _ = x.shape
            packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
            out, _ = self.lstm(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=T)
            mask = torch.arange(T, device=x.device)[None, :] < lengths[:, None]  # (B,T) True = frame asli
            if self.attention:
                score = self.att_v(torch.tanh(self.att_w(out))).squeeze(-1)
                score = score.masked_fill(~mask, -1e9)
                alpha = torch.softmax(score, dim=1)
            else:  # mean pooling bermask (baseline)
                alpha = mask.float() / mask.sum(1, keepdim=True)
            ctx = (alpha.unsqueeze(-1) * out).sum(1)
            return self.head(ctx), alpha


def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    if HAS_TORCH:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------------
# Data & split
# ----------------------------------------------------------------------------
def split_train_val(rest_idx: np.ndarray, y: np.ndarray, subject: np.ndarray, seed: int):
    """Pecah sisa fold menjadi train/val per signer (±80/20)."""
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    tr, va = next(iter(sgkf.split(np.zeros(len(rest_idx)), y[rest_idx], groups=subject[rest_idx])))
    return rest_idx[tr], rest_idx[va]


def prepare_fold(d, Xsel, valid, f, seed, n_classes):
    fold, y, subject = d["fold"], d["y"], d["subject"]
    te = np.where(fold == f)[0]
    rest = np.where(fold != f)[0]
    tr, va = split_train_val(rest, y, subject, seed + int(f))
    assert not (set(subject[tr]) & set(subject[va]) or set(subject[tr]) & set(subject[te])
                or set(subject[va]) & set(subject[te])), "Signer bocor antar train/val/test"
    mask = np.zeros(len(y), dtype=bool)
    mask[tr] = True
    Xs, mean, std = standardize(Xsel, valid, mask)
    miss = [c for c in range(n_classes) if (y[tr] == c).sum() == 0 or (y[va] == c).sum() == 0]
    return tr, va, te, Xs, miss


def subset_masks(n_frames: np.ndarray) -> dict:
    return {"semua": np.ones(len(n_frames), bool), "N<30": n_frames < 30, "N>=30": n_frames >= 30}


def calc_metrics(yt, yp) -> dict:
    if len(yt) == 0:
        return {"n": 0, "acc": np.nan, "macro_f1": np.nan}
    # Hitung macro-F1 hanya atas kelas yang punya sampel asli di yt (penting untuk subset N<30 / N>=30 & LOSO)
    labels_true = np.unique(yt)
    return {"n": int(len(yt)), "acc": float(accuracy_score(yt, yp)),
            "macro_f1": float(f1_score(yt, yp, labels=labels_true, average="macro", zero_division=0))}


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
def predict(model, X, L, Y, idx, bs=256):
    model.eval()
    logits_all, alpha_all, loss_sum = [], [], 0.0
    crit = nn.CrossEntropyLoss(reduction="sum")
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            b = torch.from_numpy(idx[i:i + bs]).to(X.device)
            lg, al = model(X[b], L[b])
            loss_sum += crit(lg, Y[b]).item()
            logits_all.append(lg.cpu())
            alpha_all.append(al.cpu())
    logits = torch.cat(logits_all)
    probs = torch.softmax(logits, dim=1).numpy()
    return loss_sum / len(idx), probs, torch.cat(alpha_all).numpy()


def train_fold(args, Xin, lengths, y, tr, va, te, n_classes, device, log, fold_id=None, history_rows=None):
    X = torch.from_numpy(Xin).to(device)
    L = torch.from_numpy(lengths).to(device)
    Y = torch.from_numpy(y).to(device)

    model = BiLSTMAttn(Xin.shape[-1], n_classes, args.hidden, args.layers, args.dropout, not args.no_attention).to(device)
    weight = None
    if args.class_weight:
        cnt = np.bincount(y[tr], minlength=n_classes).clip(min=1)
        weight = torch.tensor(cnt.sum() / (n_classes * cnt), dtype=torch.float32, device=device)
    crit = nn.CrossEntropyLoss(weight=weight, label_smoothing=args.label_smoothing)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=5)

    rng = np.random.default_rng(args.seed)
    best = {"f1": -1.0, "loss": np.inf, "state": None, "epoch": 0}
    bad = 0
    for epoch in range(1, args.epochs + 1):
        # Catat lr pada AWAL epoch (sebelum sched.step) bila --save-history aktif
        lr_awal = float(opt.param_groups[0]["lr"]) if history_rows is not None else None
        model.train()
        perm = tr[rng.permutation(len(tr))]
        tl, nb = 0.0, 0
        tr_correct, tr_total, tr_loss_raw_sum = 0, 0, 0.0
        for i in range(0, len(perm), args.batch_size):
            b = torch.from_numpy(perm[i:i + args.batch_size]).to(device)
            logits, _ = model(X[b], L[b])
            loss = crit(logits, Y[b])
            if history_rows is not None:
                with torch.no_grad():
                    ld = logits.detach()
                    tr_correct += int((ld.argmax(1) == Y[b]).sum().item())
                    tr_total += int(Y[b].numel())
                    tr_loss_raw_sum += float(nn.functional.cross_entropy(ld, Y[b], reduction="sum").item())
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += loss.item()
            nb += 1
        vloss, vprob, _ = predict(model, X, L, Y, va)
        vpred = vprob.argmax(1)
        vf1 = f1_score(y[va], vpred, average="macro", zero_division=0)
        vacc = accuracy_score(y[va], vpred)
        sched.step(vf1)
        is_best = False
        if vf1 > best["f1"] + 1e-6 or (abs(vf1 - best["f1"]) <= 1e-6 and vloss < best["loss"]):
            best.update(f1=vf1, loss=vloss, epoch=epoch, state=copy.deepcopy(model.state_dict()))
            bad = 0
            is_best = True
        else:
            bad += 1
        if history_rows is not None:
            history_rows.append(
                {
                    "fold": int(fold_id) if fold_id is not None else -1,
                    "epoch": int(epoch),
                    "lr": lr_awal,
                    "train_loss": float(tl / nb),
                    "train_loss_raw": float(tr_loss_raw_sum / max(tr_total, 1)),
                    "train_acc": float(tr_correct / max(tr_total, 1)),
                    "val_loss": float(vloss),
                    "val_acc": float(vacc),
                    "val_f1": float(vf1),
                    "is_best": bool(is_best),
                }
            )
        if epoch == 1 or epoch % 5 == 0:
            log(f"    ep {epoch:>3} | train loss {tl / nb:.4f} | val loss {vloss:.4f} acc {vacc:.3f} F1 {vf1:.3f} "
                f"| lr {opt.param_groups[0]['lr']:.1e}")
        if bad >= args.patience:
            log(f"    early stop di epoch {epoch} (terbaik epoch {best['epoch']}, val F1 {best['f1']:.3f})")
            break

    model.load_state_dict(best["state"])
    _, tprob, talpha = predict(model, X, L, Y, te)
    return model, tprob, talpha, best


# ----------------------------------------------------------------------------
def make_synthetic(path: Path, n=300, n_classes=6, n_signers=10, seed=0):
    """Data sintetis berformat features_norm.npz untuk uji alur (--smoke)."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, n_classes, n)
    subject = rng.integers(1, n_signers + 1, n)
    L = rng.integers(10, 31, n)
    fm = (np.arange(30)[None, :] < L[:, None]).astype(np.uint8)
    X = rng.normal(0, 1, (n, 30, 345)).astype(np.float32)
    X += (y[:, None, None] * 0.5) * (np.arange(345)[None, None, :] % 7 == 0)  # sinyal kelas
    X *= fm[..., None]
    det = np.ones((n, 30, 4), np.uint8) * fm[..., None]
    groups = np.unique(subject)
    sg = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    fold = np.zeros(n, int)
    for f, (_, te) in enumerate(sg.split(np.zeros(n), y, groups=subject)):
        fold[te] = f
    np.savez_compressed(path, X_norm=X, det_mask=det, frame_mask=fm, y=y, fold=fold, subject=subject,
                        label_names=np.array([f"kelas{i}" for i in range(n_classes)]),
                        n_frames=L, files=np.array([f"v{i}.mp4" for i in range(n)]))


def main() -> None:
    ap = argparse.ArgumentParser(description="BiLSTM + Temporal Attention, 5 fold per signer.")
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--variant", choices=list(VARIANTS), default="hands_pose_lips")
    ap.add_argument("--no-z", action="store_true", help="Pakai x,y saja (tanpa z).")
    ap.add_argument("--det-channels", action="store_true", help="Tempel 4 kanal det_mask ke fitur.")
    ap.add_argument("--no-attention", action="store_true", help="Ganti attention dengan mean pooling bermask.")
    ap.add_argument("--folds", type=int, nargs="*", default=None, help="Fold yang dijalankan (default semua).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--class-weight", action="store_true")
    ap.add_argument("--save-attention", action="store_true")
    ap.add_argument("--save-history", action="store_true", help="Simpan riwayat LR & metrik train/val per epoch ke history.csv.")
    ap.add_argument("--check-data", action="store_true", help="Cek data, split, dan standardisasi tanpa training.")
    ap.add_argument("--smoke", action="store_true", help="Uji alur dengan data sintetis (1 fold, 3 epoch).")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    tmpdir = None
    if args.smoke:
        tmpdir = tempfile.TemporaryDirectory()
        args.data = Path(tmpdir.name) / "synthetic.npz"
        make_synthetic(args.data)
        args.out_dir = Path(tmpdir.name) / "results"
        args.epochs, args.folds, args.variant, args.patience = 3, [0], "hands", 3
        print("[smoke] memakai data sintetis")

    d = load_norm(args.data)
    use_z = not args.no_z
    y = d["y"].astype(np.int64)
    n_classes = len(d["label_names"])
    names = [str(s) for s in d["label_names"]]
    n_frames = d["n_frames"].astype(int)
    lengths = d["frame_mask"].sum(1).astype(np.int64)
    folds_all = sorted(int(f) for f in np.unique(d["fold"]))
    folds = args.folds if args.folds is not None and len(args.folds) else folds_all

    Xsel, valid = select_features(d, args.variant, use_z)
    extra = d["det_mask"].astype(np.float32) if args.det_channels else None
    F = Xsel.shape[-1] + (4 if args.det_channels else 0)
    run_name = args.run_name or (f"{args.variant}_{'xyz' if use_z else 'xy'}"
                                 f"{'_det' if args.det_channels else ''}"
                                 f"_{'mean' if args.no_attention else 'att'}_s{args.seed}")
    print(f"Run: {run_name} | data {Xsel.shape[0]} video | fitur/timestep {F} | kelas {n_classes} | fold {folds}")

    if args.check_data:
        for f in folds:
            tr, va, te, Xs, miss = prepare_fold(d, Xsel, valid, f, args.seed, n_classes)
            sub = d["subject"]
            print(f"fold {f}: train {len(tr)} ({len(set(sub[tr]))} signer) | val {len(va)} ({len(set(sub[va]))}) "
                  f"| test {len(te)} ({len(set(sub[te]))}) | %N<30 test {(n_frames[te] < 30).mean():.1%} "
                  f"| padding nol: {bool((Xs[~d['frame_mask'].astype(bool)] == 0).all())}"
                  + (f" | kelas tak ada di train/val: {[names[c] for c in miss]}" if miss else ""))
        print("Cek data selesai.")
        return

    if not HAS_TORCH:
        raise SystemExit("PyTorch belum terpasang. Pasang dulu (lihat pytorch.org), lalu jalankan ulang.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    out = args.out_dir / run_name
    (out / "models").mkdir(parents=True, exist_ok=True)
    if args.save_attention:
        (out / "attention").mkdir(exist_ok=True)
    (out / "config.json").write_text(json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                                                indent=2), encoding="utf-8")
    log = print
    print(f"Device: {device}")

    pred_rows, fold_rows = [], []
    history_rows = [] if args.save_history else None
    t0 = time.time()
    for f in folds:
        set_seed(args.seed + f)
        tr, va, te, Xs, miss = prepare_fold(d, Xsel, valid, f, args.seed, n_classes)
        Xin = np.concatenate([Xs, extra], axis=-1) if extra is not None else Xs
        log(f"\n=== Fold {f} | train {len(tr)} | val {len(va)} | test {len(te)} ===")
        if miss:
            log(f"  PERINGATAN: kelas tidak ada di train/val: {[names[c] for c in miss]}")
        model, tprob, talpha, best = train_fold(args, Xin.astype(np.float32), lengths, y, tr, va, te,
                                                n_classes, device, log, fold_id=f, history_rows=history_rows)
        tpred = tprob.argmax(1)
        torch.save(model.state_dict(), out / "models" / f"fold{f}.pt")
        if args.save_attention:
            np.save(out / "attention" / f"attn_fold{f}.npy", talpha)
        for sname, m in subset_masks(n_frames[te]).items():
            r = calc_metrics(y[te][m], tpred[m])
            fold_rows.append({"fold": f, "subset": sname, **r, "best_epoch": best["epoch"], "val_f1": best["f1"]})
        s = next(r for r in fold_rows[::-1] if r["fold"] == f and r["subset"] == "semua")
        log(f"  TEST fold {f}: acc {s['acc']:.4f} | macro-F1 {s['macro_f1']:.4f} (epoch terbaik {best['epoch']})")
        for k, i in enumerate(te):
            pred_rows.append({"file": str(d["files"][i]), "y_true": int(y[i]), "y_pred": int(tpred[k]),
                              "conf": float(tprob[k].max()), "n_frames": int(n_frames[i]),
                              "subject": int(d["subject"][i]), "fold": int(f)})
        log(f"  waktu berjalan: {(time.time() - t0) / 60:.1f} menit")

    # ---- agregasi ----------------------------------------------------------
    pr = pd.DataFrame(pred_rows)
    fm_df = pd.DataFrame(fold_rows)
    pr.to_csv(out / "predictions.csv", index=False)
    fm_df.to_csv(out / "fold_metrics.csv", index=False)
    if args.save_history and history_rows:
        pd.DataFrame(history_rows).to_csv(out / "history.csv", index=False)

    summary = {"run": run_name, "folds": folds}
    print("\n================ RINGKASAN ================")
    for sname in ["semua", "N<30", "N>=30"]:
        g = fm_df[(fm_df.subset == sname) & (fm_df.n > 0)]
        m = subset_masks(pr["n_frames"].to_numpy())[sname]
        pooled = calc_metrics(pr.y_true[m].to_numpy(), pr.y_pred[m].to_numpy())
        summary[sname] = {"pooled": pooled, "acc_mean": float(g.acc.mean()), "acc_sd": float(g.acc.std(ddof=1)) if len(g) > 1 else None,
                          "f1_mean": float(g.macro_f1.mean()), "f1_sd": float(g.macro_f1.std(ddof=1)) if len(g) > 1 else None}
        sd_a = f"{g.acc.std(ddof=1):.4f}" if len(g) > 1 else "n/a"
        sd_f = f"{g.macro_f1.std(ddof=1):.4f}" if len(g) > 1 else "n/a"
        print(f"{sname:<6} (n={pooled['n']:>4}) | acc {g.acc.mean():.4f} ± {sd_a} | macro-F1 {g.macro_f1.mean():.4f} ± {sd_f} "
              f"| gabungan acc {pooled['acc']:.4f} F1 {pooled['macro_f1']:.4f}")
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    yt, yp = pr.y_true.to_numpy(), pr.y_pred.to_numpy()
    cm = confusion_matrix(yt, yp, labels=list(range(n_classes)))
    pd.DataFrame(cm, index=names, columns=names).to_csv(out / "confusion_matrix.csv")
    short = pr.n_frames.to_numpy() < 30
    rows = []
    for c in range(n_classes):
        mc = yt == c
        rows.append({"kelas": names[c], "n": int(mc.sum()),
                     "recall": float((yp[mc] == c).mean()) if mc.any() else np.nan,
                     "f1": float(f1_score(yt == c, yp == c, zero_division=0)),
                     "n_short": int((mc & short).sum()),
                     "recall_short": float((yp[mc & short] == c).mean()) if (mc & short).any() else np.nan,
                     "recall_long": float((yp[mc & ~short] == c).mean()) if (mc & ~short).any() else np.nan})
    pc = pd.DataFrame(rows).round(4)
    pc.to_csv(out / "per_class.csv", index=False)
    print("\nKelas dengan recall terendah:")
    print(pc.sort_values("recall").head(8).to_string(index=False))
    print(f"\nHasil tersimpan di: {out}")
    if tmpdir:
        tmpdir.cleanup()


if __name__ == "__main__":
    main()
