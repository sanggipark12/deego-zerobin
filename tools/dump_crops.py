"""YOLOX 검출 박스/크롭 덤프 (decode_in_model true vs false 비교).

테스트 프레임 몇 장에 대해 두 디코딩 모드로 박스를 그려 저장하고,
최고 신뢰도 크롭을 함께 저장한다. 박스가 정상인지 눈으로 확인하기 위한 디버그 도구.

사용:
    python -m tools.dump_crops --per-class 3
"""
import argparse
import glob
import os

import cv2

from src.detection.yolox_onnx import YoloxOnnxDetector
from src.utils.config import load_config

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def make_detector(cfg, decode):
    return YoloxOnnxDetector(
        cfg.yolox.weights, input_size=tuple(cfg.yolox.input_size),
        conf_thre=cfg.yolox.conf_thre, nms_thre=cfg.yolox.nms_thre,
        decode_in_model=decode, class_agnostic=cfg.yolox.class_agnostic,
        fallback_full_frame=False, device="cpu",
    )


def draw(img_bgr, dets, color):
    vis = img_bgr.copy()
    h, w = vis.shape[:2]
    for (x1, y1, x2, y2, score) in dets:
        # inf/NaN/범위초과 방어 (잘못된 디코딩 모드 진단용)
        coords = [x1, y1, x2, y2]
        if any((c != c) or (c in (float("inf"), float("-inf"))) for c in coords):
            continue
        x1 = max(-10, min(w + 10, x1)); x2 = max(-10, min(w + 10, x2))
        y1 = max(-10, min(h + 10, y1)); y2 = max(-10, min(h + 10, y2))
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(vis, p1, p2, color, 2)
        cv2.putText(vis, f"{score:.2f}", (int(x1), max(0, int(y1) - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return vis


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--per-class", type=int, default=3)
    p.add_argument("--out", default="outputs/exp1/crop_debug")
    args = parse = p.parse_args()

    cfg = load_config(args.config)
    test_dir = cfg.data.test_dir
    os.makedirs(args.out, exist_ok=True)

    det_true = make_detector(cfg, decode=True)
    det_false = make_detector(cfg, decode=False)

    classes = cfg.data.classes
    summary = []
    for cls in classes:
        cdir = os.path.join(test_dir, cls)
        paths = [p for p in sorted(glob.glob(os.path.join(cdir, "*")))
                 if p.lower().endswith(IMG_EXTS)][:args.per_class]
        for path in paths:
            img = cv2.imread(path)
            if img is None:
                continue
            stem = f"{cls}_{os.path.splitext(os.path.basename(path))[0]}"

            dets_t = det_true.detect(img)
            dets_f = det_false.detect(img)
            summary.append((stem, len(dets_t), len(dets_f)))

            # 박스 시각화: 초록=decode_in_model True, 빨강=False
            vis = draw(img, dets_t, (0, 255, 0))
            vis = draw(vis, dets_f, (0, 0, 255))
            cv2.imwrite(os.path.join(args.out, f"{stem}_box.jpg"), vis)

            # 최고신뢰도 크롭 (각 모드). FALSE 모드는 inf 박스로 죽을 수 있어 방어.
            try:
                crop_t = det_true.detect_and_crop_best(img)
            except (OverflowError, ValueError):
                crop_t = None
            try:
                crop_f = det_false.detect_and_crop_best(img)
            except (OverflowError, ValueError):
                crop_f = None
            if crop_t is not None:
                cv2.imwrite(os.path.join(args.out, f"{stem}_crop_TRUE.jpg"),
                            cv2.cvtColor(crop_t, cv2.COLOR_RGB2BGR))
            if crop_f is not None:
                cv2.imwrite(os.path.join(args.out, f"{stem}_crop_FALSE.jpg"),
                            cv2.cvtColor(crop_f, cv2.COLOR_RGB2BGR))

    print(f"입력 크기(자동감지): {det_true.input_size}")
    print(f"{'image':40s} {'#det(TRUE)':>12s} {'#det(FALSE)':>12s}")
    for stem, nt, nf in summary:
        print(f"{stem:40s} {nt:>12d} {nf:>12d}")
    print(f"\n덤프 위치: {args.out}  (초록=decode True, 빨강=decode False)")


if __name__ == "__main__":
    main()
