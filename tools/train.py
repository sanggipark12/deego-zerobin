"""학습 진입점: data/ 를 train/val 로 분할해 EfficientNet+ECA 분류기를 학습한다.

사용 예:
    python -m tools.train --config configs/default.yaml --run-name exp1
    python -m tools.train --run-name smoke --epochs 1
"""
import argparse
import os

import torch
from torch.utils.data import DataLoader

from src.data.dataset import (build_class_to_idx, build_splits,
                              save_class_to_idx, save_samples_manifest)
from src.data.transforms import build_eval_transforms, build_train_transforms
from src.engine.trainer import Trainer
from src.models.efficientnet_eca import build_model
from src.utils.config import apply_overrides, load_config
from src.utils.logging import get_logger

logger = get_logger("train")


def parse_args():
    p = argparse.ArgumentParser(description="zerobin 분류기 학습")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--run-name", required=True, help="실행 이름 (outputs/<run-name>/)")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--base", default=None, help="b0|b1|b2")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--device", default=None, help="cuda|cpu")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    cfg = apply_overrides(cfg, {
        "train.epochs": args.epochs,
        "model.base": args.base,
        "train.batch_size": args.batch_size,
        "device": args.device,
    })

    device = cfg.device if torch.cuda.is_available() or cfg.device == "cpu" else "cpu"
    if device != cfg.device:
        logger.warning("CUDA 미사용 가능 -> device=%s 로 대체", device)

    run_dir = os.path.join(cfg.output.root, args.run_name)
    os.makedirs(run_dir, exist_ok=True)

    classes = list(cfg.data.classes)
    class_to_idx = build_class_to_idx(classes)
    save_class_to_idx(class_to_idx, os.path.join(run_dir, "class_to_idx.json"))

    input_size = tuple(cfg.model.input_size)
    train_tf = build_train_transforms(input_size)
    eval_tf = build_eval_transforms(input_size)

    splits = build_splits(
        list(cfg.data.real_dirs), list(cfg.data.supp_dirs), class_to_idx,
        train_tf, eval_tf, val_split=cfg.data.val_split,
        test_split=cfg.data.test_split,
        min_test_per_class=cfg.data.min_test_per_class, seed=cfg.data.seed,
    )
    train_ds, val_ds = splits["train"], splits["val"]
    logger.info("train=%d, val=%d, test_real=%d, test_supp=%d, classes=%s",
                len(train_ds), len(val_ds), len(splits["test_real"]),
                len(splits["test_supp"]), classes)
    if len(train_ds) == 0:
        raise RuntimeError(
            f"{cfg.data.real_dirs} / {cfg.data.supp_dirs} 에 학습 이미지가 없습니다.")

    # 홀드아웃 테스트셋을 매니페스트로 저장 -> tools.test 가 동일 분할을 재현
    save_samples_manifest(splits["test_real"].samples,
                          os.path.join(run_dir, "test_real_manifest.json"))
    save_samples_manifest(splits["test_supp"].samples,
                          os.path.join(run_dir, "test_supp_manifest.json"))

    train_loader = DataLoader(train_ds, batch_size=cfg.train.batch_size,
                              num_workers=cfg.train.num_workers, shuffle=True,
                              pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.train.batch_size,
                            num_workers=cfg.train.num_workers, shuffle=False,
                            pin_memory=True)

    model = build_model(base=cfg.model.base, num_classes=len(classes),
                        ratio=cfg.model.ratio, k_size=cfg.model.k_size)

    trainer = Trainer(model, cfg, classes, run_dir, device=device)
    best_path = trainer.fit(train_loader, val_loader, args.run_name)
    logger.info("학습 완료. best=%s", best_path)


if __name__ == "__main__":
    main()
