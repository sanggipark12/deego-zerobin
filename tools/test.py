"""테스트 진입점: test_data/ 전체 프레임 -> YOLOX 크롭 -> 분류 평가.

사용 예:
    python -m tools.test --run-name exp1
    python -m tools.test --run-name exp1 --weights outputs/exp1/weights/exp1_finetune.pth
"""
import argparse
import os

import torch

from src.data.dataset import load_class_to_idx
from src.data.transforms import build_eval_transforms
from src.detection.yolox_onnx import YoloxOnnxDetector
from src.engine.evaluator import evaluate_detection_pipeline
from src.models.efficientnet_eca import build_model
from src.utils.config import apply_overrides, load_config
from src.utils.logging import get_logger
from src.utils.plotting import plot_confusion_matrix

logger = get_logger("test")


def parse_args():
    p = argparse.ArgumentParser(description="zerobin 검출+분류 테스트")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--run-name", required=True)
    p.add_argument("--weights", default=None, help="분류기 .pth (기본: best finetune)")
    p.add_argument("--device", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    cfg = apply_overrides(cfg, {"device": args.device})

    device = cfg.device if torch.cuda.is_available() or cfg.device == "cpu" else "cpu"

    run_dir = os.path.join(cfg.output.root, args.run_name)
    class_to_idx = load_class_to_idx(os.path.join(run_dir, "class_to_idx.json"))
    class_names = [c for c, _ in sorted(class_to_idx.items(), key=lambda kv: kv[1])]

    weights_path = args.weights or os.path.join(
        run_dir, "weights", f"{args.run_name}_finetune.pth")

    model = build_model(base=cfg.model.base, num_classes=len(class_names),
                        ratio=cfg.model.ratio, k_size=cfg.model.k_size,
                        pretrained=False)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device)
    logger.info("분류기 로드: %s", weights_path)

    detector = YoloxOnnxDetector(
        cfg.yolox.weights, input_size=tuple(cfg.yolox.input_size),
        conf_thre=cfg.yolox.conf_thre, nms_thre=cfg.yolox.nms_thre,
        decode_in_model=cfg.yolox.decode_in_model,
        class_agnostic=cfg.yolox.class_agnostic,
        fallback_full_frame=cfg.yolox.fallback_full_frame, device=device,
    )

    eval_tf = build_eval_transforms(tuple(cfg.model.input_size))
    result = evaluate_detection_pipeline(
        model, detector, cfg.data.test_dir, class_to_idx, eval_tf, device=device)

    records_dir = os.path.join(run_dir, "records")
    plots_dir = os.path.join(run_dir, "plots")
    os.makedirs(records_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    if result.get("report"):
        logger.info("정확도=%.4f, precision=%.4f",
                    result["accuracy"], result["precision"])
        print(result["report"])
        with open(os.path.join(records_dir, f"{args.run_name}_test_report.txt"),
                  "w", encoding="utf-8") as f:
            f.write(f"검출 실패: {result['n_no_detection']}/{result['n_total']}\n\n")
            f.write(result["report"])
        plot_confusion_matrix(result["labels"], result["preds"], class_names,
                              os.path.join(plots_dir, f"{args.run_name}_test_cm.png"))
    else:
        logger.warning("평가 가능한 검출 결과가 없습니다 (검출 실패 %d/%d).",
                       result["n_no_detection"], result["n_total"])


if __name__ == "__main__":
    main()
