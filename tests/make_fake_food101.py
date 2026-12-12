"""Create a tiny fake Food-101 folder (random images) for a quick pipeline check.

It mimics the nested Kaggle layout: <out>/food-101/food-101/{images,meta}.

    python tests/make_fake_food101.py /tmp/fake_raw
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from food101.classes import CLASSES  # noqa: E402

root = Path(sys.argv[1]) / "food-101" / "food-101"
rng = np.random.default_rng(0)
train, test = {}, {}
for k, c in enumerate(CLASSES):
    (root / "images" / c).mkdir(parents=True, exist_ok=True)
    ids = [f"{c}/{1000 + i}" for i in range(26)]
    base = rng.integers(0, 255, size=3)
    for rel in ids:
        arr = np.clip(base + rng.normal(0, 40, size=(300, 400, 3)), 0, 255).astype("uint8")
        Image.fromarray(arr).save(root / "images" / f"{rel}.jpg")
    train[c], test[c] = ids[:20], ids[20:]
(root / "meta").mkdir(exist_ok=True)
(root / "meta" / "train.json").write_text(json.dumps(train))
(root / "meta" / "test.json").write_text(json.dumps(test))
(root / "meta" / "train.txt").write_text("\n".join(i for v in train.values() for i in v) + "\n")
(root / "meta" / "test.txt").write_text("\n".join(i for v in test.values() for i in v) + "\n")
print(f"Fake dataset at {root}")
