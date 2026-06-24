"""평가 엔진.
- evaluate_classifier: 크롭 이미지 분류 평가(검증셋용).
- evaluate_detection_pipeline: 전체 프레임 -> YOLOX 크롭 -> 분류 (테스트셋용)."""
import glob
import os

import cv2
import torch
from PIL import Image

from ..utils.logging import get_logger
from ..utils.metrics import accuracy, text_report, weighted_precision

logger = get_logger(__name__)

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


@torch.no_grad()
def evaluate_classifier(model, loader, device="cuda"):
    model.eval()
    all_labels, all_preds = [], []
    for data, label in loader:
        data = data.to(device)
        preds = model(data).argmax(1).cpu()
        all_labels.extend(label.numpy())
        all_preds.extend(preds.numpy())
    return {
        "accuracy": accuracy(all_labels, all_preds),
        "precision": weighted_precision(all_labels, all_preds),
        "labels": all_labels,
        "preds": all_preds,
    }


@torch.no_grad()
def evaluate_detection_pipeline(model, detector, test_dir, class_to_idx,
                                eval_transform, device="cuda"):
    """test_dir/<class>/* 전체 프레임마다 YOLOX 로 최고 신뢰도 객체를 크롭해 분류.
    폴더명을 GT 라벨로 사용. 검출 실패 이미지는 별도 집계."""
    model.eval()
    all_labels, all_preds = [], []
    n_no_detection = 0
    n_total = 0

    for class_name, gt_idx in class_to_idx.items():
        class_dir = os.path.join(test_dir, class_name)
        paths = [p for p in sorted(glob.glob(os.path.join(class_dir, "*")))
                 if p.lower().endswith(IMG_EXTS)]
        for path in paths:
            n_total += 1
            img_bgr = cv2.imread(path)
            if img_bgr is None:
                logger.warning("이미지 로드 실패: %s", path)
                continue

            crop_rgb = detector.detect_and_crop_best(img_bgr)
            if crop_rgb is None:
                n_no_detection += 1
                continue

            tensor = eval_transform(Image.fromarray(crop_rgb)).unsqueeze(0).to(device)
            pred = int(model(tensor).argmax(1).item())
            all_labels.append(gt_idx)
            all_preds.append(pred)

    class_names = [c for c, _ in sorted(class_to_idx.items(), key=lambda kv: kv[1])]
    result = {
        "n_total": n_total,
        "n_no_detection": n_no_detection,
        "n_evaluated": len(all_labels),
        "labels": all_labels,
        "preds": all_preds,
    }
    if all_labels:
        result["accuracy"] = accuracy(all_labels, all_preds)
        result["precision"] = weighted_precision(all_labels, all_preds)
        result["report"] = text_report(all_labels, all_preds, target_names=class_names)
    logger.info("테스트 프레임 %d개 중 검출 실패 %d개, 평가 %d개",
                n_total, n_no_detection, len(all_labels))
    return result
