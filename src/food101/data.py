"""Dataset, split, and transform code shared by every model.

All models read the same split file (data/food20/split.json), so they see the
exact same training, validation and test images.
"""

from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .utils import load_json, seed_worker

# ImageNet statistics. Used for both models so the only difference between
# them is the architecture and initialization, not the input pipeline.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transforms(image_size: int, train: bool) -> transforms.Compose:
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.5, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize(int(round(image_size * 256 / 224))),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class FoodSubset(Dataset):
    """Images listed in split.json, as (relative_path, label) pairs."""

    def __init__(self, data_dir: str | Path, split: str, transform=None):
        self.data_dir = Path(data_dir)
        meta = load_json(self.data_dir / "split.json")
        self.classes = meta["classes"]
        self.samples = [(p, int(y)) for p, y in meta[split]]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        rel_path, label = self.samples[idx]
        img = Image.open(self.data_dir / "images" / rel_path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label

    def path(self, idx: int) -> Path:
        return self.data_dir / "images" / self.samples[idx][0]


def make_loader(data_dir, split: str, image_size: int, batch_size: int,
                num_workers: int, seed: int, device: torch.device) -> DataLoader:
    train = split == "train"
    ds = FoodSubset(data_dir, split, build_transforms(image_size, train=train))
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=train,
        drop_last=train,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
        worker_init_fn=seed_worker,
        generator=g,
    )
