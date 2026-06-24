"""추론 진입점: 단일 이미지 또는 폴더의 전체 프레임 -> YOLOX 크롭 -> 분류.

사용 예:
    python -m tools.infer --run-name exp1 --input some_frame.jpg
    python -m tools.infer --run-name exp1 --input frames/ --save-vis outputs/vis
"""
import argparse
import glob
import os

import cv2
import torch
from PIL import Image

from src.data.dataset import load_class_to_idx
from src.data.transforms import build_eval_transforms
from src.detection.yolox_onnx import YoloxOnnxDetector
from src.models.efficientnet_eca import build_model
from src.utils.config import apply_overrides, load_config
from src.utils.logging import get_logger

logger = get_logger("infer")
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def parse_args():
    p = argparse.ArgumentParser(description="zerobin 검출+분류 추론")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--run-name", required=True)
    p.add_argument("--input", required=True, help="이미지 파일 또는 폴더")
    p.add_argument("--weights", default=None)
    p.add_argument("--save-vis", default=None, help="박스/크롭 시각화 저장 폴더")
    p.add_argument("--device", default=None)
    return p.parse_args()


def collect_inputs(path):
    if os.path.isdir(path):
        return [p for p in sorted(glob.glob(os.path.join(path, "*")))
                if p.lower().endswith(IMG_EXTS)]
    return [path]


def main():
    args = parse_args()
    cfg = load_config(args.config)
    cfg = apply_overrides(cfg, {"device": args.device})
    device = cfg.device if torch.cuda.is_available() or cfg.device == "cpu" else "cpu"

    run_dir = os.path.join(cfg.output.root, args.run_name)
    class_to_idx = load_class_to_idx(os.path.join(run_dir, "class_to_idx.json"))
    idx_to_class = {v: k for k, v in class_to_idx.items()}

    weights_path = args.weights or os.path.join(
        run_dir, "weights", f"{args.run_name}_finetune.pth")

    model = build_model(base=cfg.model.base, num_classes=len(class_to_idx),
                        ratio=cfg.model.ratio, k_size=cfg.model.k_size,
                        pretrained=False)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device).eval()

    detector = YoloxOnnxDetector(
        cfg.yolox.weights, input_size=tuple(cfg.yolox.input_size),
        conf_thre=cfg.yolox.conf_thre, nms_thre=cfg.yolox.nms_thre,
        decode_in_model=cfg.yolox.decode_in_model,
        class_agnostic=cfg.yolox.class_agnostic,
        fallback_full_frame=cfg.yolox.fallback_full_frame, device=device,
    )
    eval_tf = build_eval_transforms(tuple(cfg.model.input_size))

    if args.save_vis:
        os.makedirs(args.save_vis, exist_ok=True)

    for path in collect_inputs(args.input):
        img_bgr = cv2.imread(path)
        if img_bgr is None:
            logger.warning("로드 실패: %s", path)
            continue

        dets = detector.detect(img_bgr)
        if not dets:
            logger.info("%s -> 검출 없음", os.path.basename(path))
            continue

        x1, y1, x2, y2, score = max(dets, key=lambda d: d[4])
        crop_rgb = detector.detect_and_crop_best(img_bgr)
        tensor = eval_tf(Image.fromarray(crop_rgb)).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1)[0]
            pred = int(probs.argmax().item())
        logger.info("%s -> %s (p=%.3f, det_score=%.3f)",
                    os.path.basename(path), idx_to_class[pred],
                    float(probs[pred]), score)

        if args.save_vis:
            vis = img_bgr.copy()
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.putText(vis, f"{idx_to_class[pred]} {float(probs[pred]):.2f}",
                        (int(x1), max(0, int(y1) - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 0), 2)
            out = os.path.join(args.save_vis, os.path.basename(path))
            cv2.imwrite(out, vis)


if __name__ == "__main__":
    main()
