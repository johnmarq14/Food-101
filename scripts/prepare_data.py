"""Build the 20-class Food-101 subset and the fixed train/val/test split.

Data source (pick one)
  --source kaggle  (default) download the Kaggle dataset linked in the
                   assignment, dansbecker/food-101, with kagglehub
  --source local   use a copy you already downloaded and unzipped; point
                   --raw-root at the folder (any nesting is fine)
  --source official  download the original archive from ETH Zurich

Steps
1. Find Food-101's images/ and meta/ folders (zips/tars found inside are
   extracted automatically).
2. Keep the 20 classes in src/food101/classes.py.
3. Test set = the official Food-101 test list meta/test.txt (250 per class).
   The official training list meta/train.txt (750 per class) is split per
   class into train and validation with a fixed seed (default 85% / 15%).
4. Remove exact duplicate images that appear in more than one split
   (checked by MD5 hash), so no image leaks from train into val/test.
5. Resize every image so its shorter side is --resize pixels (default 256)
   and write it to --out. This makes training much faster than decoding the
   original 512-pixel JPEGs every epoch.
6. Write split.json (the split used by every model) and class_counts.csv.

Usage
    python scripts/prepare_data.py                                   # Kaggle
    python scripts/prepare_data.py --source local --raw-root ~/Downloads/archive
"""

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from food101.classes import CLASSES  # noqa: E402

KAGGLE_DATASET = "dansbecker/food-101"


def _skip(name: str) -> bool:
    """macOS zip junk (__MACOSX, ._files) and hidden folders are never data."""
    return name == "__MACOSX" or name.startswith(".")


def _has_real_jpgs(folder: Path) -> bool:
    return any(not p.name.startswith("._") for p in folder.glob("*.jpg"))


def find_images_dir(raw_root: Path):
    """Find a folder that has one sub-folder of real JPEGs per class (images/steak/...)."""
    for dirpath, dirnames, _ in os.walk(raw_root):
        dirnames[:] = sorted(d for d in dirnames if not _skip(d))
        here = Path(dirpath)
        if all(c in dirnames for c in CLASSES) and all(_has_real_jpgs(here / c) for c in CLASSES):
            return here
        dirnames[:] = [d for d in dirnames if d not in CLASSES]
    return None


def find_food101(raw_root: Path):
    """Return (meta_dir or None, images_dir) for a Food-101 copy anywhere under raw_root.

    Handles the official layout (food-101/{images,meta}) and Kaggle layouts,
    which nest the same folders one or more levels deeper. Prefers the images/
    folder that sits next to meta/. If no meta/ folder with the official lists
    exists, meta_dir is None.
    """
    meta_dir = None
    for dirpath, dirnames, filenames in os.walk(raw_root):
        # Never descend into image folders (100k files) or macOS junk.
        dirnames[:] = sorted(d for d in dirnames
                             if d != "images" and d not in CLASSES and not _skip(d))
        if Path(dirpath).name == "meta" and ("train.txt" in filenames
                                             or "train.json" in filenames):
            meta_dir = Path(dirpath)
            break
    if meta_dir is not None:
        for base in (meta_dir.parent, meta_dir.parent.parent):
            images = base / "images"
            if images.is_dir() and all(_has_real_jpgs(images / c) for c in CLASSES
                                       if (images / c).is_dir()) \
                    and all((images / c).is_dir() for c in CLASSES):
                return meta_dir, images
    images_dir = find_images_dir(raw_root)
    if images_dir is None:
        return None
    return meta_dir, images_dir


def extract_archives(raw_root: Path) -> bool:
    """Extract any Food-101 zip/tar archive found under raw_root. Returns True if any."""
    archives = [p for p in raw_root.rglob("*")
                if p.is_file() and p.name.endswith((".zip", ".tar.gz", ".tgz", ".tar"))
                and "__MACOSX" not in p.parts and not p.name.startswith("._")]
    for a in archives:
        dest = a.parent / (a.name.split(".")[0] + "_extracted")
        if dest.exists():
            continue
        print(f"Extracting {a} -> {dest} (this can take several minutes)...")
        shutil.unpack_archive(str(a), str(dest))
    return bool(archives)


def read_split_list(meta_dir: Path, name: str) -> dict:
    """Read the official meta/<name>.txt (or .json) list as {class: [class/id, ...]}."""
    txt = meta_dir / f"{name}.txt"
    if txt.exists():
        out = {}
        for line in txt.read_text().split():
            out.setdefault(line.split("/")[0], []).append(line)
        return out
    with open(meta_dir / f"{name}.json") as f:
        return json.load(f)


def download_kaggle(raw_root: Path) -> Path:
    try:
        import kagglehub
    except ImportError:
        sys.exit("kagglehub is not installed. Run: pip install -r requirements.txt")
    print(f"Downloading {KAGGLE_DATASET} from Kaggle (about 5 GB)...")
    try:
        path = kagglehub.dataset_download(KAGGLE_DATASET, output_dir=str(raw_root / "kaggle"))
    except Exception as e:  # most often: no Kaggle API token set up
        sys.exit(f"Kaggle download failed: {e}\n"
                 "Set up a Kaggle API token (see README, 'Get the data'), or download the "
                 "zip from the Kaggle page and use --source local.")
    return Path(path)


def resize_one(job):
    src, dst, size = job
    dst = Path(dst)
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    img = Image.open(src).convert("RGB")
    if size > 0:
        w, h = img.size
        scale = size / min(w, h)
        if scale < 1:
            img = img.resize((round(w * scale), round(h * scale)), Image.BICUBIC)
    img.save(dst, "JPEG", quality=95)


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["kaggle", "local", "official"], default="kaggle")
    ap.add_argument("--raw-root", default="data/raw",
                    help="where the raw dataset is downloaded to (or already lives, for local)")
    ap.add_argument("--out", default="data/food20", help="output folder")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resize", type=int, default=256,
                    help="shorter side in pixels; 0 keeps the original size")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    raw_root = Path(args.raw_root).expanduser()
    out = Path(args.out)
    raw_root.mkdir(parents=True, exist_ok=True)

    found = find_food101(raw_root)
    if found is None and args.source == "kaggle":
        download_kaggle(raw_root)
        found = find_food101(raw_root)
    elif found is None and args.source == "official":
        from torchvision.datasets import Food101
        print("Downloading the official Food-101 archive (about 5 GB)...")
        Food101(root=str(raw_root), split="train", download=True)
        found = find_food101(raw_root)
    if found is None and extract_archives(raw_root):
        found = find_food101(raw_root)
    if found is None:
        sys.exit(f"Could not find Food-101's images/ and meta/ folders under {raw_root}.")
    meta_dir, images_dir = found
    print(f"Using images in {images_dir}")
    if meta_dir is not None:
        print(f"Using the official split lists in {meta_dir}")
        official_train = read_split_list(meta_dir, "train")
        official_test = read_split_list(meta_dir, "test")
    else:
        # Fallback: no official lists in this copy. Make a seeded 750/250
        # split per class, the same proportions as the official one.
        print("WARNING: no meta/train.txt found; making a seeded 750/250 split per class.")
        official_train, official_test = {}, {}
        frng = random.Random(args.seed)
        for cls in CLASSES:
            ids = sorted(f"{cls}/{p.stem}" for p in (images_dir / cls).glob("*.jpg"))
            frng.shuffle(ids)
            n_test = round(len(ids) * 0.25)
            official_test[cls], official_train[cls] = ids[:n_test], ids[n_test:]
    missing = [c for c in CLASSES if c not in official_train]
    if missing:
        sys.exit(f"Classes not in Food-101: {missing}")

    rng = random.Random(args.seed)
    splits = {"train": [], "val": [], "test": []}
    for label, cls in enumerate(CLASSES):
        items = sorted(official_train[cls])
        rng.shuffle(items)
        n_val = round(len(items) * args.val_frac)
        splits["val"] += [(f"{p}.jpg", label) for p in sorted(items[:n_val])]
        splits["train"] += [(f"{p}.jpg", label) for p in sorted(items[n_val:])]
        splits["test"] += [(f"{p}.jpg", label) for p in sorted(official_test[cls])]

    # Remove exact duplicates across splits (train wins, then val).
    print("Checking for duplicate images across splits...")
    seen = {}
    removed = []
    for split in ("train", "val", "test"):
        kept = []
        for rel, label in splits[split]:
            h = md5(images_dir / rel)
            if h in seen and seen[h][0] != split:
                removed.append({"split": split, "image": rel, "duplicate_of": seen[h][1]})
                continue
            seen.setdefault(h, (split, rel))
            kept.append((rel, label))
        splits[split] = kept
    print(f"Removed {len(removed)} cross-split duplicates")

    jobs = [(str(images_dir / rel), str(out / "images" / rel), args.resize)
            for split in splits.values() for rel, _ in split]
    print(f"Writing {len(jobs)} images to {out / 'images'} ...")
    with Pool(args.workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(resize_one, jobs, chunksize=64), 1):
            if i % 2000 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}")

    meta = {
        "classes": CLASSES,
        "seed": args.seed,
        "val_frac": args.val_frac,
        "resize_shorter_side": args.resize,
        "removed_duplicates": removed,
        **{k: [[p, y] for p, y in v] for k, v in splits.items()},
    }
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "split.json", "w") as f:
        json.dump(meta, f)

    with open(out / "class_counts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "class", "train", "val", "test"])
        for label, cls in enumerate(CLASSES):
            counts = [sum(1 for _, y in splits[s] if y == label)
                      for s in ("train", "val", "test")]
            w.writerow([label, cls, *counts])
    sizes = {k: len(v) for k, v in splits.items()}
    print(f"Done. Split sizes: {sizes}. Wrote {out / 'split.json'}")


if __name__ == "__main__":
    main()
