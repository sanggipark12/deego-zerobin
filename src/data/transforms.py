"""이미지 변환. deego-ai-v3 train_efficientnet.py 의 ResizeWithPadding 및
train/test 변환 파이프라인을 그대로 계승한다."""
import torchvision.transforms as T
import torchvision.transforms.functional as TF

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


def build_train_transforms(input_size=(224, 224)):
    return T.Compose([
        ResizeWithPadding(input_size),
        T.ColorJitter(brightness=0.2, contrast=0.1, saturation=0.2, hue=0.05),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomVerticalFlip(p=0.5),
        T.ToTensor(),
        T.RandomErasing(p=0.2, scale=(0.02, 0.1), ratio=(0.3, 3.3)),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def build_eval_transforms(input_size=(224, 224)):
    return T.Compose([
        ResizeWithPadding(input_size),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
