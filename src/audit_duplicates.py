"""WP0/WP1: duplicate and overlap audit.

Hashes every image in one or more manifests, finds exact and near-duplicates
with perceptual hashing (pHash, dHash), groups them into clusters with
union-find at several thresholds, and reports:

  summary.csv           per dataset and threshold: images, clusters, % in duplicate
                        clusters, clusters with conflicting labels
  split_leakage.csv     % of official-test images with a near-duplicate in official-train
  overlap_matrix_t*.csv share of images in dataset X with a near-duplicate in dataset Y
  clusters.csv          cluster ID of every image at every threshold (use as groups)
  pairs_for_labelling.csv + pairs/  random pairs per distance band for manual checking

The cluster count at pHash threshold 0 and 14 can be compared directly with
PelviNeXt (PCOSGen: 3,471 and 225).

Usage:
    python src/audit_duplicates.py --manifests data/manifests/kaggle_us.csv --tag kaggle_us
    python src/audit_duplicates.py --manifests data/manifests/*.csv --tag all
"""
import argparse
import hashlib
import random
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

THRESHOLDS = [0, 2, 4, 6, 8, 10, 12, 14, 16]
BANDS = [(0, 0), (1, 4), (5, 8), (9, 12), (13, 14), (15, 16), (17, 20)]


def hash_image(path):
    with Image.open(path) as im:
        im.load()
        w, h = im.size
        rgb = im.convert("RGB")
        md5 = hashlib.md5(np.asarray(rgb).tobytes()).hexdigest()  # decoded pixels, not file bytes
        gray = rgb.convert("L")
        ph = int(str(imagehash.phash(gray)), 16)
        dh = int(str(imagehash.dhash(gray)), 16)
    return md5, ph, dh, w, h


class UnionFind:
    def __init__(self, n):
        self.p = np.arange(n)

    def find(self, x):
        root = x
        while self.p[root] != root:
            root = self.p[root]
        while self.p[x] != root:
            self.p[x], x = root, self.p[x]
        return root

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)

    def labels(self):
        return np.array([self.find(i) for i in range(len(self.p))])


def near_pairs(hashes, max_t, chunk=2048):
    """All pairs (i<j) with Hamming distance <= max_t. Returns arrays i, j, d."""
    h = np.array(hashes, dtype=np.uint64)
    n = len(h)
    I, J, D = [], [], []
    for s in tqdm(range(0, n, chunk), desc="pairwise distances"):
        block = h[s:s + chunk]
        d = np.bitwise_count(block[:, None] ^ h[None, :]).astype(np.int16)
        ii, jj = np.nonzero(d <= max_t)
        ii = ii + s
        keep = jj > ii
        I.append(ii[keep]); J.append(jj[keep]); D.append(d[ii[keep] - s, jj[keep]])
    return np.concatenate(I), np.concatenate(J), np.concatenate(D)


def side_by_side(a, b, out, size=256):
    ims = []
    for p in (a, b):
        im = Image.open(p).convert("RGB")
        im.thumbnail((size, size))
        canvas = Image.new("RGB", (size, size), "white")
        canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
        ims.append(canvas)
    pair = Image.new("RGB", (size * 2 + 8, size), "white")
    pair.paste(ims[0], (0, 0)); pair.paste(ims[1], (size + 8, 0))
    pair.save(out, quality=90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", nargs="+", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--pairs-per-band", type=int, default=50)
    ap.add_argument("--overlap-threshold", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed)

    out = Path("results/audit") / args.tag
    out.mkdir(parents=True, exist_ok=True)
    df = pd.concat([pd.read_csv(m) for m in args.manifests], ignore_index=True)

    # 1. hashes (cached)
    cache = out / "hashes.csv"
    if cache.exists() and len(pd.read_csv(cache)) == len(df):
        h = pd.read_csv(cache)
        df[["md5", "phash", "dhash", "width", "height"]] = h[["md5", "phash", "dhash", "width", "height"]]
        df["phash"] = df["phash"].map(lambda x: int(x, 16)); df["dhash"] = df["dhash"].map(lambda x: int(x, 16))
    else:
        res = [hash_image(p) for p in tqdm(df["path"], desc="hashing")]
        df["md5"], df["phash"], df["dhash"], df["width"], df["height"] = zip(*res)
        save = df.copy()
        save["phash"] = save["phash"].map(lambda x: f"{x:016x}")
        save["dhash"] = save["dhash"].map(lambda x: f"{x:016x}")
        save.to_csv(cache, index=False)

    n = len(df)
    # 2. clusters: exact pixel MD5, then pHash at each threshold
    clusters = pd.DataFrame({"path": df["path"], "dataset": df["dataset"]})
    clusters["c_md5"] = df.groupby("md5").ngroup()
    I, J, D = near_pairs(df["phash"].tolist(), max(THRESHOLDS + [b[1] for b in BANDS]))
    for t in THRESHOLDS:
        uf = UnionFind(n)
        sel = D <= t
        for a, b in zip(I[sel], J[sel]):
            uf.union(a, b)
        clusters[f"c_phash{t}"] = uf.labels()
    clusters.to_csv(out / "clusters.csv", index=False)

    # 3. summary per dataset and threshold
    rows = []
    for col in ["c_md5"] + [f"c_phash{t}" for t in THRESHOLDS]:
        for ds in sorted(df["dataset"].unique()) + ["ALL"]:
            m = (df["dataset"] == ds) if ds != "ALL" else np.ones(n, bool)
            c = clusters.loc[m, col]
            sizes = c.map(c.value_counts())
            lab = df.loc[m].assign(c=c.values).dropna(subset=["label"])
            conflicts = int((lab.groupby("c")["label"].nunique() > 1).sum())
            rows.append({"dataset": ds, "method": col.replace("c_", ""), "images": int(m.sum()),
                         "clusters": int(c.nunique()),
                         "pct_images_in_dup_clusters": round(100 * (sizes > 1).mean(), 2),
                         "largest_cluster": int(sizes.max()),
                         "label_conflict_clusters": conflicts})
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)
    print(summary.to_string(index=False))

    # 4. official train/test leakage (within each dataset)
    leak = []
    for ds in df["dataset"].unique():
        m = (df["dataset"] == ds).values
        tr = set(np.where(m & (df["split_official"] == "train").values)[0])
        te = np.where(m & (df["split_official"] == "test").values)[0]
        if not len(tr) or not len(te):
            continue
        for t in THRESHOLDS:
            sel = D <= t
            linked = set()
            for a, b in zip(I[sel], J[sel]):
                if a in tr and b not in tr: linked.add(b)
                elif b in tr and a not in tr: linked.add(a)
            k = sum(1 for x in te if x in linked)
            leak.append({"dataset": ds, "phash_threshold": t, "test_images": len(te),
                         "test_with_dup_in_train": k, "pct": round(100 * k / len(te), 2)})
    if leak:
        leak = pd.DataFrame(leak)
        leak.to_csv(out / "split_leakage.csv", index=False)
        print("\nOfficial-split leakage (test images with a near-duplicate in train):")
        print(leak.to_string(index=False))

    # 5. cross-dataset overlap matrix
    dsets = sorted(df["dataset"].unique())
    if len(dsets) > 1:
        t = args.overlap_threshold
        sel = D <= t
        dsv = df["dataset"].values
        hit = {(x, y): set() for x in dsets for y in dsets}
        for a, b in zip(I[sel], J[sel]):
            hit[(dsv[a], dsv[b])].add(a); hit[(dsv[b], dsv[a])].add(b)
        mat = pd.DataFrame(index=dsets, columns=dsets, dtype=float)
        for x in dsets:
            nx = (dsv == x).sum()
            for y in dsets:
                mat.loc[x, y] = round(100 * len(hit[(x, y)]) / nx, 2) if x != y else np.nan
        mat.to_csv(out / f"overlap_matrix_t{t}.csv")
        print(f"\n% of images in ROW dataset with a near-duplicate (pHash <= {t}) in COLUMN dataset:")
        print(mat.to_string())

    # 6. pairs for manual labelling
    pdir = out / "pairs"; pdir.mkdir(exist_ok=True)
    prs = []
    for lo, hi in BANDS:
        idx = np.where((D >= lo) & (D <= hi))[0].tolist()
        for k in random.sample(idx, min(args.pairs_per_band, len(idx))):
            a, b = I[k], J[k]
            fn = f"d{D[k]:02d}_{a}_{b}.jpg"
            side_by_side(df.at[a, "path"], df.at[b, "path"], pdir / fn)
            prs.append({"pair_image": fn, "distance": int(D[k]), "band": f"{lo}-{hi}",
                        "path_a": df.at[a, "path"], "path_b": df.at[b, "path"],
                        "dhash_distance": int(bin(int(df.at[a, "dhash"]) ^ int(df.at[b, "dhash"])).count("1")),
                        "is_duplicate (fill in: 1/0)": ""})
    pd.DataFrame(prs).to_csv(out / "pairs_for_labelling.csv", index=False)
    print(f"\n{len(prs)} pairs saved for manual labelling in {pdir}")


if __name__ == "__main__":
    main()
