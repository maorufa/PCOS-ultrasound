"""Add a 'source scan' grouping to an audit's clusters.csv.

In the Kaggle set every original scan was augmented many times, and all copies
of one scan share the same image size (and class). Grouping by class + image
size therefore puts all copies of one original scan in the same group.

Usage:
    python src/add_source_groups.py --tag kaggle_us

Reads  results/audit/<tag>/hashes.csv and clusters.csv
Writes results/audit/<tag>/clusters_with_source.csv  (new column: c_source)
"""
import argparse
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    d = Path("results/audit") / args.tag

    h = pd.read_csv(d / "hashes.csv")
    c = pd.read_csv(d / "clusters.csv")
    assert (h["path"].values == c["path"].values).all(), "hashes.csv and clusters.csv are not in the same order"

    c["c_source"] = (h["label"].astype("Int64").astype(str) + "_" +
                     h["width"].astype(str) + "x" + h["height"].astype(str)).values
    c.to_csv(d / "clusters_with_source.csv", index=False)

    summary = h.assign(source=c["c_source"]).groupby(["label", "source"]).size().rename("images")
    print(f"{c['c_source'].nunique()} source groups (class + image size):")
    print(summary.to_string())
    print(f"\nWritten: {d / 'clusters_with_source.csv'}")


if __name__ == "__main__":
    main()