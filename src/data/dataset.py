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


def save_samples_manifest(samples, path):
    """samples([(path, label_idx), ...]) 를 JSON 리스트로 저장."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump([[p, int(lbl)] for p, lbl in samples], f,
                  ensure_ascii=False, indent=2)


def load_samples_manifest(path):
    """save_samples_manifest 로 저장한 매니페스트를 (path, label_idx) 리스트로 로드."""
    with open(path, "r", encoding="utf-8") as f:
        return [(p, int(lbl)) for p, lbl in json.load(f)]


def _group_by_class(samples):
    by_class = {}
    for path, label in samples:
        by_class.setdefault(label, []).append((path, label))
    return by_class


def _stratified_holdout(by_class, ratio, min_count, rng):
    """클래스별로 max(round(n*ratio), min(min_count, n)) 장을 홀드아웃, 나머지는 잔여.
    반환: (holdout_samples, rest_samples). rng 로 결정적 셔플."""
    holdout, rest = [], []
    for label, items in by_class.items():
        items = items[:]
        rng.shuffle(items)
        n = len(items)
        n_hold = max(int(round(n * ratio)), min(min_count, n))
        holdout.extend(items[:n_hold])
        rest.extend(items[n_hold:])
    return holdout, rest


def build_splits(real_dirs, supp_dirs, class_to_idx, train_transform,
                 eval_transform, val_split=0.2, test_split=0.2,
                 min_test_per_class=5, seed=42):
    """실환경/보충 소스를 소스별로 테스트 홀드아웃한 뒤 나머지를 합쳐 train/val 분할.

    반환: {"train", "val", "test_real", "test_supp"} 각각 FolderClassificationDataset.
    - test_real / test_supp 는 학습 풀에서 제외됨(누수 없음, 반환 전 assert 검증).
    - test_real 은 배포 환경(컨베이어) 주 지표, test_supp 는 보조 지표.
    """
    rng = random.Random(seed)

    def collect_dirs(dirs):
        samples = []
        for d in dirs:
            samples.extend(FolderClassificationDataset._collect(d, class_to_idx))
        return samples

    real_samples = collect_dirs(real_dirs)
    supp_samples = collect_dirs(supp_dirs)

    test_real, real_rest = _stratified_holdout(
        _group_by_class(real_samples), test_split, min_test_per_class, rng)
    test_supp, supp_rest = _stratified_holdout(
        _group_by_class(supp_samples), test_split, min_test_per_class, rng)

    # 잔여를 합쳐 train/val 로 클래스별 stratified 분할 (holdout=val, rest=train)
    val_samples, train_samples = _stratified_holdout(
        _group_by_class(real_rest + supp_rest), val_split, 0, rng)

    rng.shuffle(train_samples)
    rng.shuffle(val_samples)

    # 누수 검증: 테스트 경로가 학습/검증 경로와 겹치지 않아야 함
    train_val_paths = {p for p, _ in train_samples} | {p for p, _ in val_samples}
    test_paths = {p for p, _ in test_real} | {p for p, _ in test_supp}
    overlap = train_val_paths & test_paths
    assert not overlap, f"테스트-학습 누수 감지: {len(overlap)}개 경로 중복"

    def make(samples, tf):
        return FolderClassificationDataset(
            img_dir=None, class_to_idx=class_to_idx, transform=tf, samples=samples)

    return {
        "train": make(train_samples, train_transform),
        "val": make(val_samples, eval_transform),
        "test_real": make(test_real, eval_transform),
        "test_supp": make(test_supp, eval_transform),
    }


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
