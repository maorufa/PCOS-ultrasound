"""WP0 pilot: does a naive split inflate performance compared with a grouped split?

Protocol A (literature): official train/test split if the dataset has one,
                         otherwise a stratified random image-level split.
Protocol B (grouped):    StratifiedGroupKFold, duplicate clusters as groups,
                         so near-duplicates never sit on both sides.

Two modes:
  linear   (default, minutes)  frozen ImageNet ResNet-50 features + logistic
           regression; features are extracted once and reused for every split.
  finetune (slower)            fine-tunes ResNet-50 end to end on each split.

Usage:
    python src/pilot_split_compare.py --manifest data/manifests/kaggle_us.csv \
        --clusters results/audit/kaggle_us/clusters.csv --group-col c_phash8
    python src/pilot_split_compare.py ... --mode finetune --epochs 5
"""
import argparse
import json
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)  # sklearn parameter-rename notices
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------- data
class ImgDS(Dataset):
    def __init__(self, paths, labels, tf):
        self.p, self.y, self.tf = list(paths), list(labels), tf

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        return self.tf(Image.open(self.p[i]).convert("RGB")), int(self.y[i])


def transforms(model, train):
    cfg = timm.data.resolve_data_config({}, model=model)
    return timm.data.create_transform(**cfg, is_training=train,
                                      **({"hflip": 0.5, "scale": (0.8, 1.0)} if train else {}))


# ---------------------------------------------------------------- metrics
def metrics(y, p, thr=0.5):
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    auroc = roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan  # undefined if test has one class
    return {"auroc": auroc, "accuracy": accuracy_score(y, yhat),
            "balanced_acc": balanced_accuracy_score(y, yhat),
            "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
            "specificity": tn / (tn + fp) if tn + fp else np.nan}


def bootstrap_ci(y, p, key="auroc", n=1000, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(metrics(y[idx], p[idx])[key])
    return np.percentile(vals, [2.5, 97.5]) if vals else (np.nan, np.nan)


# ---------------------------------------------------------------- splits
def protocol_a(df, n_rep, seed):
    if (df["split_official"] == "train").any() and (df["split_official"] == "test").any():
        tr = np.where(df["split_official"] == "train")[0]
        te = np.where(df["split_official"] == "test")[0]
        yield "A_official", tr, te
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for k, (tr, te) in enumerate(skf.split(df, df["label"])):
        if k >= n_rep:
            break
        yield f"A_random_fold{k}", tr, te


def protocol_b(df, groups, n_rep, seed):
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for k, (tr, te) in enumerate(sgkf.split(df, df["label"], groups)):
        if k >= n_rep:
            break
        yield f"B_grouped_fold{k}", tr, te


def leak_rate(groups, tr, te):
    g_tr = set(groups[tr])
    return float(np.mean([g in g_tr for g in groups[te]]))


# ---------------------------------------------------------------- models
@torch.no_grad()
def extract_features(paths, cache):
    if cache.exists():
        return np.load(cache)
    model = timm.create_model("resnet50", pretrained=True, num_classes=0).to(DEVICE).eval()
    dl = DataLoader(ImgDS(paths, [0] * len(paths), transforms(model, False)), batch_size=64, num_workers=0)
    feats = [model(x.to(DEVICE)).cpu().numpy() for x, _ in tqdm(dl, desc="features")]
    feats = np.concatenate(feats)
    np.save(cache, feats)
    return feats


def run_linear(X, y, tr, te, seed):
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000, class_weight="balanced",
                                                            random_state=seed))
    clf.fit(X[tr], y[tr])
    return clf.predict_proba(X[te])[:, 1]


def run_finetune(paths, y, tr, te, seed, epochs, bs=32, lr=1e-4):
    torch.manual_seed(seed)
    model = timm.create_model("resnet50", pretrained=True, num_classes=1).to(DEVICE)
    tf_tr, tf_te = transforms(model, True), transforms(model, False)
    dl_tr = DataLoader(ImgDS(paths[tr], y[tr], tf_tr), batch_size=bs, shuffle=True, num_workers=0)
    dl_te = DataLoader(ImgDS(paths[te], y[te], tf_te), batch_size=64, num_workers=0)
    pos_w = torch.tensor([(y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1)], device=DEVICE)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(dl_tr))
    for ep in range(epochs):
        model.train()
        for x, t in tqdm(dl_tr, desc=f"epoch {ep + 1}/{epochs}", leave=False):
            opt.zero_grad()
            loss = lossf(model(x.to(DEVICE)).squeeze(1), t.float().to(DEVICE))
            loss.backward(); opt.step(); sched.step()
    model.eval()
    with torch.no_grad():
        return np.concatenate([torch.sigmoid(model(x.to(DEVICE)).squeeze(1)).cpu().numpy() for x, _ in dl_te])


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--clusters", required=True)
    ap.add_argument("--group-col", default="c_phash8")
    ap.add_argument("--mode", choices=["linear", "finetune"], default="linear")
    ap.add_argument("--folds", type=int, default=5, help="folds per protocol to run")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_csv(args.manifest).dropna(subset=["label"]).reset_index(drop=True)
    cl = pd.read_csv(args.clusters).set_index("path")
    groups = cl.loc[df["path"], args.group_col].to_numpy()
    y = df["label"].astype(int).to_numpy()
    paths = df["path"].to_numpy()
    name = Path(args.manifest).stem
    out = Path("results/pilot") / name
    out.mkdir(parents=True, exist_ok=True)
    print(f"{name}: {len(df)} images, {len(np.unique(groups))} groups ({args.group_col}), device={DEVICE}")

    X = extract_features(paths, out / "resnet50_features.npy") if args.mode == "linear" else None

    rows = []
    splits = list(protocol_a(df, args.folds, args.seed)) + list(protocol_b(df, groups, args.folds, args.seed))
    for split_name, tr, te in splits:
        p = run_linear(X, y, tr, te, args.seed) if args.mode == "linear" else \
            run_finetune(paths, y, tr, te, args.seed, args.epochs)
        m = metrics(y[te], p)
        lo, hi = bootstrap_ci(y[te], p)
        m.update({"split": split_name, "protocol": split_name[0], "n_train": len(tr), "n_test": len(te),
                  "test_leak_rate": leak_rate(groups, tr, te), "auroc_ci_lo": lo, "auroc_ci_hi": hi})
        rows.append(m)
        print(f"{split_name:22s} AUROC {m['auroc']:.3f} [{lo:.3f}-{hi:.3f}]  acc {m['accuracy']:.3f}  "
              f"leak {m['test_leak_rate']:.1%}")

    res = pd.DataFrame(rows)
    res.to_csv(out / f"results_{args.mode}_{args.group_col}.csv", index=False)
    folds = res[res["split"].str.contains("fold")]
    agg = folds.groupby("protocol")[["auroc", "accuracy", "balanced_acc", "test_leak_rate"]].agg(["mean", "std"])
    print("\nMean over folds (A = random image-level, B = grouped):")
    print(agg.round(3).to_string())
    gap = folds.query("protocol=='A'")["auroc"].mean() - folds.query("protocol=='B'")["auroc"].mean()
    print(f"\nAUROC inflation (A minus B): {gap:+.3f}")
    print("Go/no-go rule from the plan: gap >= 0.05 or duplication > 20% -> full Q1 plan.")
    (out / f"summary_{args.mode}_{args.group_col}.json").write_text(
        json.dumps({"auroc_gap_A_minus_B": gap, "group_col": args.group_col, "mode": args.mode}, indent=2))


if __name__ == "__main__":
    main()