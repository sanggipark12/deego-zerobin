"""이미지 변환. deego-ai-v3 train_efficientnet.py 의 ResizeWithPadding 및
train/test 변환 파이프라인을 계승한다.
학습 증강은 테스트(저조도/검은 배경) 도메인 갭을 메우도록 밝기/감마를 강화했다."""
import random

import numpy as np
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class ResizeWithPadding:
    """종횡비를 유지한 채 target size 로 리사이즈하고 남는 영역을 padding 으로 채운다."""

    def __init__(self, size, fill_color=(119, 127, 123)):  # 데이터셋 mean_rgb
        self.size = size
        self.fill_color = fill_color

    def __call__(self, img):
        w, h = img.size  # PIL Image 전제
        target_w, target_h = self.size

        scale = min(target_w / w, target_h / h)
        new_w, new_h = int(w * scale), int(h * scale)
        resized = TF.resize(img, (new_h, new_w))

        pad_left = (target_w - new_w) // 2
        pad_top = (target_h - new_h) // 2
        pad_right = target_w - new_w - pad_left
        pad_bottom = target_h - new_h - pad_top

        return TF.pad(resized, [pad_left, pad_top, pad_right, pad_bottom],
                      fill=self.fill_color)


class RandomBackgroundReplace:
    """배경을 검(또는 어둡게)으로 치환하는 증강. 분할 마스크가 없으므로
    네 모서리 픽셀의 중앙값을 배경색으로 보고, 그 색과 chroma 거리가 가까운
    픽셀을 배경으로 간주해 치환한다. 학습 크롭(밝은/녹색 매트 배경)을
    어두운 검은 배경 테스트 도메인에 맞추기 위함. 원본 크롭(리사이즈 전)에 적용.
    """

    def __init__(self, p=0.5, thresh=60, corner=8, fill_max=30):
        self.p = p
        self.thresh = thresh        # 배경 판정 색거리 임계값
        self.corner = corner        # 모서리 샘플 크기(px)
        self.fill_max = fill_max    # 치환색을 [0, fill_max] 어두운 회색에서 랜덤

    def __call__(self, img):
        if random.random() >= self.p:
            return img
        arr = np.asarray(img.convert("RGB")).astype(np.int16)
        h, w = arr.shape[:2]
        c = min(self.corner, h, w)
        if c <= 0:
            return img
        corners = np.concatenate([
            arr[:c, :c].reshape(-1, 3), arr[:c, -c:].reshape(-1, 3),
            arr[-c:, :c].reshape(-1, 3), arr[-c:, -c:].reshape(-1, 3)])
        bg = np.median(corners, axis=0)
        dist = np.sqrt(((arr - bg) ** 2).sum(axis=2))
        mask = dist < self.thresh
        fill = random.randint(0, self.fill_max)
        out = arr.copy()
        out[mask] = fill
        return Image.fromarray(out.astype(np.uint8))


class RandomBrightnessShift:
    """비대칭 밝기 스케일. 어두운 쪽으로 치우쳐 저조도 테스트 도메인을 모사한다.
    ColorJitter 의 brightness 는 1 중심 대칭이라 어둡게 편향할 수 없어 별도 구현."""

    def __init__(self, factor_range=(0.35, 1.1), p=0.8):
        self.lo, self.hi = factor_range
        self.p = p

    def __call__(self, img):
        if random.random() < self.p:
            img = TF.adjust_brightness(img, random.uniform(self.lo, self.hi))
        return img


class RandomGamma:
    """랜덤 감마 보정. gamma>1 이면 중간톤이 어두워져 저노출을 모사한다."""

    def __init__(self, gamma_range=(0.7, 2.0), p=0.6):
        self.lo, self.hi = gamma_range
        self.p = p

    def __call__(self, img):
        if random.random() < self.p:
            img = TF.adjust_gamma(img, random.uniform(self.lo, self.hi))
        return img


def build_train_transforms(input_size=(224, 224), aug=None):
    """aug: config 의 augment 노드(dict). 없으면 저조도 도메인 대응 기본값 사용."""
    aug = aug or {}
    g = aug.get  # 짧은 접근자

    return T.Compose([
        RandomBackgroundReplace(p=g("bg_replace_p", 0.5),
                                thresh=g("bg_replace_thresh", 60),
                                fill_max=g("bg_replace_fill_max", 30)),
        ResizeWithPadding(input_size),
        RandomBrightnessShift(tuple(g("brightness_range", (0.35, 1.1))),
                              p=g("brightness_p", 0.8)),
        RandomGamma(tuple(g("gamma_range", (0.7, 2.0))), p=g("gamma_p", 0.6)),
        T.ColorJitter(brightness=0.0, contrast=g("contrast", 0.4),
                      saturation=g("saturation", 0.3), hue=g("hue", 0.05)),
        T.RandomGrayscale(p=g("grayscale_p", 0.1)),
        T.RandomHorizontalFlip(p=g("hflip_p", 0.5)),
        T.RandomVerticalFlip(p=g("vflip_p", 0.5)),
        T.ToTensor(),
        T.RandomErasing(p=g("erasing_p", 0.2), scale=(0.02, 0.1), ratio=(0.3, 3.3)),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def build_eval_transforms(input_size=(224, 224)):
    return T.Compose([
        ResizeWithPadding(input_size),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


class DeterministicDarken:
    """고정 밝기/감마 어둡게. proxy-val 용 (랜덤 아님, 매번 동일). picklable."""

    def __init__(self, brightness=0.5, gamma=1.6):
        self.brightness = brightness
        self.gamma = gamma

    def __call__(self, img):
        img = TF.adjust_brightness(img, self.brightness)
        img = TF.adjust_gamma(img, self.gamma)
        return img


def build_dark_eval_transforms(input_size=(224, 224), brightness=0.5, gamma=1.6):
    """결정적으로 어둡게 만든 eval 변환. 어두운 테스트 도메인에 가까운 selection 신호용."""
    return T.Compose([
        ResizeWithPadding(input_size),
        DeterministicDarken(brightness=brightness, gamma=gamma),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
