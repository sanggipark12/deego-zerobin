"""폴더 기반 분류 데이터셋. deego-ai-v3 custom_dataset.ClearPets 를 계승하되
라벨 매핑을 config 로 고정(결정적)하고 train/val stratified 분할을 제공한다."""
import glob
import json
import os
import random

from PIL import Image
from torch.utils.data import Dataset


class FolderClassificationDataset(Dataset):
    """img_dir/<class_name>/*.{jpg,png,...} 구조. class_to_idx 로 라벨을 고정한다."""

    IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

    def __init__(self, img_dir, class_to_idx, transform=None, samples=None):
        self.img_dir = img_dir
        self.class_to_idx = class_to_idx
        self.transform = transform
        # samples 를 직접 주입하면(분할용) 그대로 사용, 아니면 디렉토리에서 수집
        self.samples = samples if samples is not None else self._collect(img_dir, class_to_idx)

    @classmethod
    def _collect(cls, img_dir, class_to_idx):
        samples = []
        for class_name, idx in class_to_idx.items():
            class_dir = os.path.join(img_dir, class_name)
            for path in sorted(glob.glob(os.path.join(class_dir, "*"))):
                if path.lower().endswith(cls.IMG_EXTS):
                    samples.append((path, idx))
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


def build_class_to_idx(classes):
    """config 의 classes 리스트 순서를 그대로 인덱스로 고정."""
    return {name: i for i, name in enumerate(classes)}


def save_class_to_idx(class_to_idx, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(class_to_idx, f, ensure_ascii=False, indent=2)


def load_class_to_idx(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_train_val_datasets(train_dir, class_to_idx, train_transform,
                             eval_transform, val_split=0.2, seed=42):
    """train_dir 를 클래스별 stratified 분할하여 (train_ds, val_ds) 반환."""
    rng = random.Random(seed)
    all_samples = FolderClassificationDataset._collect(train_dir, class_to_idx)

    by_class = {}
    for path, label in all_samples:
        by_class.setdefault(label, []).append((path, label))

    train_samples, val_samples = [], []
    for label, items in by_class.items():
        items = items[:]
        rng.shuffle(items)
        n_val = int(round(len(items) * val_split))
        val_samples.extend(items[:n_val])
        train_samples.extend(items[n_val:])

    rng.shuffle(train_samples)
    rng.shuffle(val_samples)

    train_ds = FolderClassificationDataset(
        train_dir, class_to_idx, transform=train_transform, samples=train_samples
    )
    val_ds = FolderClassificationDataset(
        train_dir, class_to_idx, transform=eval_transform, samples=val_samples
    )
    return train_ds, val_ds
