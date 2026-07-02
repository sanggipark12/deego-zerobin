"""테스트 진입점: 학습 시 홀드아웃한 크롭 테스트셋을 분류기로 직접 평가한다.

배포 대상이 컨베이어이므로 test_real(on_conveyor 홀드아웃)이 주 지표,
test_supp(aihub 홀드아웃)이 보조 지표다. 각각 분리해 리포트/혼동행렬을 저장한다.

사용 예:
    python -m tools.test --run-name exp1
    python -m tools.test --run-name exp1 --weights outputs/exp1/weights/exp1_finetune.pth
"""
import argparse
import os

import torch
from torch.utils.data import DataLoader

from src.data.dataset import (FolderClassificationDataset, load_class_to_idx,
                              load_samples_manifest)
from src.data.transforms import build_eval_transforms
from src.engine.evaluator import evaluate_classifier
from src.models.efficientnet_eca import build_model
from src.utils.config import apply_overrides, load_config
from src.utils.logging import get_logger
from src.utils.metrics import text_report
from src.utils.plotting import plot_confusion_matrix

logger = get_logger("test")


def parse_args():
    p = argparse.ArgumentParser(description="zerobin 홀드아웃 크롭 분류 테스트")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--run-name", required=True)
    p.add_argument("--weights", default=None, help="분류기 .pth (기본: best finetune)")
    p.add_argument("--device", default=None)
    return p.parse_args()


def _evaluate_split(name, label, manifest_path, model, class_to_idx, class_names,
                    eval_tf, cfg, records_dir, plots_dir, run_name, device):
    """단일 홀드아웃 매니페스트를 평가하고 리포트/혼동행렬을 저장한다."""
    if not os.path.exists(manifest_path):
        logger.warning("%s 매니페스트 없음: %s (건너뜀)", label, manifest_path)
        return
    samples = load_samples_manifest(manifest_path)
    if not samples:
        logger.warning("%s 테스트셋이 비어 있음 (건너뜀)", label)
        return

    ds = FolderClassificationDataset(img_dir=None, class_to_idx=class_to_idx,
                                     transform=eval_tf, samples=samples)
    loader = DataLoader(ds, batch_size=cfg.train.batch_size,
                        num_workers=cfg.train.num_workers, shuffle=False,
                        pin_memory=True)
    result = evaluate_classifier(model, loader, device=device)
    report = text_report(result["labels"], result["preds"], target_names=class_names)

    logger.info("[%s] n=%d accuracy=%.4f precision=%.4f",
                label, len(samples), result["accuracy"], result["precision"])
    print(f"===== {label} (n={len(samples)}) =====")
    print(report)

    with open(os.path.join(records_dir, f"{run_name}_test_{name}_report.txt"),
              "w", encoding="utf-8") as f:
        f.write(f"{label} 테스트셋 크기: {len(samples)}\n")
        f.write(f"accuracy={result['accuracy']:.4f} "
                f"precision={result['precision']:.4f}\n\n")
        f.write(report)
    plot_confusion_matrix(result["labels"], result["preds"], class_names,
                          os.path.join(plots_dir, f"{run_name}_test_{name}_cm.png"))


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

    eval_tf = build_eval_transforms(tuple(cfg.model.input_size))

    records_dir = os.path.join(run_dir, "records")
    plots_dir = os.path.join(run_dir, "plots")
    os.makedirs(records_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    # 주 지표: 실환경(on_conveyor) 홀드아웃
    _evaluate_split("real", "실환경(on_conveyor) 주 지표",
                    os.path.join(run_dir, "test_real_manifest.json"),
                    model, class_to_idx, class_names, eval_tf, cfg,
                    records_dir, plots_dir, args.run_name, device)
    # 보조 지표: aihub 홀드아웃
    _evaluate_split("supp", "보충(aihub) 보조 지표",
                    os.path.join(run_dir, "test_supp_manifest.json"),
                    model, class_to_idx, class_names, eval_tf, cfg,
                    records_dir, plots_dir, args.run_name, device)


if __name__ == "__main__":
    main()
