"""Dataset discovery, leakage-resistant splitting, and transforms."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
Sample = Tuple[str, int]


def _natural_key(value: str):
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", value)]


def discover_samples(data_dir: str | Path) -> Tuple[List[Sample], Dict[str, int]]:
    """Discover class-folder images with deterministic natural class ordering."""

    root = Path(data_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")
    class_dirs = sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: _natural_key(p.name))
    if len(class_dirs) < 2:
        raise ValueError(f"Expected at least two class folders under {root}")
    class_to_idx = {path.name: index for index, path in enumerate(class_dirs)}
    samples: List[Sample] = []
    for class_dir in class_dirs:
        pid = class_to_idx[class_dir.name]
        images = sorted(
            (p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
            key=lambda p: _natural_key(p.name),
        )
        if not images:
            raise ValueError(f"Class directory contains no supported images: {class_dir}")
        samples.extend((str(path), pid) for path in images)
    return samples, class_to_idx


def sequence_key(path: str | Path) -> str:
    """Return the source-video key encoded before `_frame_` in a crop filename."""

    stem = Path(path).stem
    return stem.split("_frame_", 1)[0] if "_frame_" in stem else stem


def _check_split_classes(splits: Dict[str, List[Sample]], num_classes: int) -> None:
    expected = set(range(num_classes))
    for name, samples in splits.items():
        if not samples:
            continue
        actual = {pid for _, pid in samples}
        if actual != expected:
            missing = sorted(expected - actual)
            raise ValueError(f"Split {name!r} is missing class IDs {missing}")


def make_group_splits(
    samples: Sequence[Sample],
    num_classes: int,
    val_ratio: float = 1 / 9,
    test_ratio: float = 2 / 9,
    seed: int = 42,
) -> Tuple[Dict[str, List[Sample]], Dict[str, List[str]]]:
    """Split entire source-video groups, preventing adjacent-frame leakage."""

    groups = sorted({sequence_key(path) for path, _ in samples}, key=_natural_key)
    if len(groups) < 3:
        raise ValueError("Group splitting needs at least three source-video groups")
    rng = random.Random(seed)
    rng.shuffle(groups)
    n_test = max(1, int(round(len(groups) * test_ratio)))
    n_val = max(1, int(round(len(groups) * val_ratio)))
    if n_test + n_val >= len(groups):
        n_test = 1
        n_val = 1
    group_split = {
        "test": sorted(groups[:n_test], key=_natural_key),
        "val": sorted(groups[n_test : n_test + n_val], key=_natural_key),
        "train": sorted(groups[n_test + n_val :], key=_natural_key),
    }
    lookup = {group: split for split, values in group_split.items() for group in values}
    splits = {name: [] for name in ("train", "val", "test")}
    for sample in samples:
        splits[lookup[sequence_key(sample[0])]].append(sample)
    _check_split_classes(splits, num_classes)
    return splits, group_split


def make_random_splits(
    samples: Sequence[Sample],
    num_classes: int,
    val_ratio: float = 1 / 9,
    test_ratio: float = 2 / 9,
    seed: int = 42,
) -> Tuple[Dict[str, List[Sample]], Dict[str, List[str]]]:
    """Stratified image-level split retained for comparison with legacy experiments."""

    if val_ratio < 0 or test_ratio < 0 or val_ratio + test_ratio >= 1:
        raise ValueError("val_ratio and test_ratio must be non-negative and sum to less than 1")

    by_pid: Dict[int, List[Sample]] = {pid: [] for pid in range(num_classes)}
    for sample in samples:
        by_pid[sample[1]].append(sample)
    splits = {name: [] for name in ("train", "val", "test")}
    for pid, pid_samples in by_pid.items():
        shuffled = sorted(pid_samples)
        random.Random(seed + pid).shuffle(shuffled)
        n_test = max(1, int(round(len(shuffled) * test_ratio))) if test_ratio > 0 else 0
        n_val = max(1, int(round(len(shuffled) * val_ratio))) if val_ratio > 0 else 0
        splits["test"].extend(shuffled[:n_test])
        splits["val"].extend(shuffled[n_test : n_test + n_val])
        splits["train"].extend(shuffled[n_test + n_val :])
    _check_split_classes(splits, num_classes)
    return splits, {}


def create_split_manifest(
    data_dir: str | Path,
    output_path: str | Path,
    split_mode: str = "group",
    val_ratio: float = 1 / 9,
    test_ratio: float = 2 / 9,
    seed: int = 42,
) -> Tuple[Dict[str, List[Sample]], Dict[str, int]]:
    """Create and save a reproducible split manifest."""

    root = Path(data_dir).resolve()
    samples, class_to_idx = discover_samples(root)
    if split_mode == "group":
        splits, groups = make_group_splits(samples, len(class_to_idx), val_ratio, test_ratio, seed)
    elif split_mode == "random":
        splits, groups = make_random_splits(samples, len(class_to_idx), val_ratio, test_ratio, seed)
    else:
        raise ValueError("split_mode must be 'group' or 'random'")

    payload = {
        "version": 1,
        "data_dir": str(root),
        "split_mode": split_mode,
        "seed": seed,
        "val_ratio": val_ratio,
        "test_ratio": test_ratio,
        "class_to_idx": class_to_idx,
        "groups": groups,
        "splits": {
            name: [{"path": str(Path(path).resolve().relative_to(root)), "pid": pid} for path, pid in values]
            for name, values in splits.items()
        },
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return splits, class_to_idx


def load_split_manifest(path: str | Path, data_dir: str | Path | None = None):
    """Load a manifest, optionally relocating it to another dataset root."""

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    root = Path(data_dir or payload["data_dir"]).resolve()
    splits = {
        name: [(str(root / item["path"]), int(item["pid"])) for item in values]
        for name, values in payload["splits"].items()
    }
    missing = [path for values in splits.values() for path, _ in values if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"Manifest references {len(missing)} missing images; first: {missing[0]}")
    return splits, {str(k): int(v) for k, v in payload["class_to_idx"].items()}, payload


class FishReIDDataset(Dataset):
    """Image dataset returning tensor, numeric identity, and source path."""

    def __init__(self, samples: Sequence[Sample], transform=None) -> None:
        self.samples = list(samples)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, pid = self.samples[index]
        with Image.open(path) as image:
            image = image.convert("RGB")
            tensor = self.transform(image) if self.transform else transforms.ToTensor()(image)
        return tensor, int(pid), path


def build_transforms(train: bool, image_height: int = 256, image_width: int = 128):
    """Build ImageNet-normalized transforms shared with tracker inference."""

    operations: List = [transforms.Resize((image_height, image_width))]
    if train:
        operations.extend(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
            ]
        )
    operations.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    if train:
        operations.append(transforms.RandomErasing(p=0.25, scale=(0.02, 0.2), value="random"))
    return transforms.Compose(operations)


def seed_worker(worker_id: int) -> None:
    """Seed data-loader workers from PyTorch's deterministic worker seed."""

    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
