"""Step 1: build a manifest (one row per image) for a dataset.

Usage:
    python src/build_manifest.py kaggle  data/raw/kaggle_us
    python src/build_manifest.py pcosgen data/raw/pcosgen

Output: data/manifests/kaggle_us.csv or data/manifests/pcosgen.csv
Columns: dataset, path, file_name, split_official, label (1 = abnormal/PCOS, 0 = normal),
         label_pco (PCOSGen only: 1 = polycystic ovary visible, 0 = not visible)
"""
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def is_readable(path):
    try:
        with Image.open(path) as im:
            im.load()
        return True
    except Exception:
        return False


def images_under(folder):
    return sorted(p for p in Path(folder).rglob("*")
                  if p.suffix.lower() in IMG_EXT and not p.name.startswith("."))


# ---------------------------------------------------------------- Kaggle
def build_kaggle(root):
    rows = []
    for p in images_under(root):
        parts = [x.lower() for x in p.parts]
        split = "train" if "train" in parts else ("test" if "test" in parts else "")
        if "notinfected" in parts:
            label = 0
        elif "infected" in parts:
            label = 1
        else:
            label = None
        rows.append({"dataset": "kaggle_us", "path": str(p), "file_name": p.name,
                     "split_official": split, "label": label})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- PCOSGen
LABEL_MAP = {"appears abnormal": 1, "appears normal": 0}
PCO_MAP = {"visible": 1, "not-visible": 0, "not visible": 0}


def read_label_file(folder):
    # "~$..." files are temporary lock files Excel creates while a file is open; ignore them
    files = [f for f in Path(folder).iterdir()
             if f.suffix.lower() in {".xlsx", ".xls", ".csv"} and not f.name.startswith(("~$", "."))]
    if len(files) != 1:
        raise SystemExit(f"Expected exactly one label file in '{folder}', found: {[f.name for f in files]}")
    f = files[0]
    lab = pd.read_csv(f) if f.suffix.lower() == ".csv" else pd.read_excel(f)
    lab = lab.iloc[:, :3].copy()
    lab.columns = ["file_name", "normal_abnormal", "pco_visible"]

    # Skip rows without a file name (PCOSGen train has one such row, labelled "Unknown")
    empty = lab["file_name"].isna() | (lab["file_name"].astype(str).str.strip() == "")
    if empty.any():
        print(f"   note: skipped {int(empty.sum())} row(s) with no file name in {f.name}:")
        print("   " + lab[empty].to_string(header=False).replace("\n", "\n   "))
    lab = lab[~empty].copy()

    lab["file_name"] = lab["file_name"].astype(str).str.strip().map(lambda s: Path(s).name)
    for c in ["normal_abnormal", "pco_visible"]:
        lab[c] = lab[c].astype(str).str.strip().str.lower()
    return lab, f.name


def build_pcosgen(root):
    parts = []
    for sub in sorted(d for d in Path(root).iterdir() if d.is_dir()):
        split = "train" if "train" in sub.name.lower() else ("test" if "test" in sub.name.lower() else "")
        lab, lab_name = read_label_file(sub)
        imgs = pd.DataFrame({"path": [str(p) for p in images_under(sub)]})
        imgs["file_name"] = imgs["path"].map(lambda s: Path(s).name)

        no_label = set(imgs["file_name"]) - set(lab["file_name"])
        no_image = set(lab["file_name"]) - set(imgs["file_name"])
        print(f"[{sub.name}] label file: {lab_name} | images: {len(imgs)} | label rows: {len(lab)} | "
              f"images without label: {len(no_label)} | labels without image: {len(no_image)}")
        if no_label:
            print("   examples without label:", sorted(no_label)[:5])
        if no_image:
            print("   examples without image:", sorted(no_image)[:5])
        dups = lab["file_name"][lab["file_name"].duplicated()]
        if len(dups):
            print(f"   WARNING: {len(dups)} file names appear twice in the label file, e.g. {dups.iloc[:3].tolist()}")

        m = imgs.merge(lab.drop_duplicates("file_name"), on="file_name", how="left")
        m["label"] = m["normal_abnormal"].map(LABEL_MAP)
        m["label_pco"] = m["pco_visible"].map(PCO_MAP)
        unknown = m.loc[m["label"].isna() & m["normal_abnormal"].notna(), "normal_abnormal"].unique()
        if len(unknown):
            print("   WARNING: unrecognised label values:", unknown)
        m["dataset"] = "pcosgen"
        m["split_official"] = split
        parts.append(m)
    df = pd.concat(parts, ignore_index=True)
    return df[["dataset", "path", "file_name", "split_official", "label", "label_pco",
               "normal_abnormal", "pco_visible"]]


# ---------------------------------------------------------------- main
def main():
    if len(sys.argv) != 3 or sys.argv[1] not in {"kaggle", "pcosgen"}:
        raise SystemExit("Usage: python src/build_manifest.py [kaggle|pcosgen] <dataset folder>")
    kind, root = sys.argv[1], sys.argv[2]
    df = build_kaggle(root) if kind == "kaggle" else build_pcosgen(root)
    if df.empty:
        raise SystemExit(f"No images found under {root}")

    name = "kaggle_us" if kind == "kaggle" else "pcosgen"
    out = Path("data/manifests") / f"{name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)

    # Remove files that cannot be opened as images (e.g. 0-byte files) and record them
    df["file_bytes"] = df["path"].map(lambda p: Path(p).stat().st_size)
    df["readable"] = df["path"].map(is_readable)
    bad = df[~df["readable"]]
    if len(bad):
        excl = Path("data/manifests") / f"{name}_excluded.csv"
        bad.to_csv(excl, index=False)
        print(f"\nExcluded {len(bad)} unreadable file(s) -> {excl}")
        for _, r in bad.iterrows():
            print(f"   {r['split_official']:5s} label={r['label']}  {r['file_bytes']} bytes  {r['file_name']}")
    df = df[df["readable"]].drop(columns="readable").reset_index(drop=True)
    df.to_csv(out, index=False)

    print(f"\n{len(df)} images written to {out}")
    print("\nCounts by split and label (1 = abnormal/PCOS, 0 = normal):")
    print(pd.crosstab(df["split_official"], df["label"].fillna(-1).astype(int), margins=True).to_string())
    if kind == "pcosgen":
        print("\nnormal/abnormal vs polycystic ovary visible:")
        print(pd.crosstab(df["normal_abnormal"], df["pco_visible"], margins=True).to_string())
    missing = int(df["label"].isna().sum())
    if missing:
        print(f"\nWARNING: {missing} images have no label (shown as -1 above).")


if __name__ == "__main__":
    main()