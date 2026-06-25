"""체크포인트별 dark proxy-val 평가.

학습에 쓰인 것과 동일한 val 분할(같은 seed/val_split)을 재현하되,
결정적으로 어둡게 만든(eval) 변환을 적용해 '어두운 도메인'에 가까운
selection 신호를 만든다. 각 체크포인트 + finetune 가중치를 평가해
어느 epoch 이 어두운 도메인에서 가장 잘 일반화하는지 비교한다.

이 지표는 모델 '선택'용이며, 최종 성능 보고는 tools.test (실제 test_dir) 로 한다.

사용:
    python -m tools.eval_checkpoints --run-name exp2
    python -m tools.eval_checkpoints --run-name exp2 --brightness 0.5 --gamma 1.6
"""
import argparse
import glob
import os
import re

import torch
from torch.utils.data import DataLoader

from src.data.dataset import build_train_val_datasets, load_class_to_idx
from src.data.transforms import build_dark_eval_transforms, build_train_transforms
from src.engine.evaluator import evaluate_classifier
from src.models.efficientnet_eca import build_model
from src.utils.config import load_config
from src.utils.logging import get_logger

logger = get_logger("eval_ckpt")


def parse_args():
    p = argparse.ArgumentParser(description="체크포인트별 dark proxy-val 평가")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--run-name", required=True)
    p.add_argument("--brightness", type=float, default=0.5,
                   help="proxy-val 고정 밝기 (<1 어둡게)")
    p.add_argument("--gamma", type=float, default=1.6,
                   help="proxy-val 고정 감마 (>1 어둡게)")
    p.add_argument("--save-best", action="store_true",
                   help="dark-val 최고 체크포인트를 weights/<run>_darkbest.pth 로 저장")
    p.add_argument("--device", default=None)
    return p.parse_args()


def _epoch_key(path):
    """정렬용: finetune 은 맨 뒤, epochN 은 N 으로."""
    m = re.search(r"_epoch(\d+)\.pth$", os.path.basename(path))
    return int(m.group(1)) if m else 10**9


def collect_checkpoints(run_dir, run_name):
    ckpts = sorted(
        glob.glob(os.path.join(run_dir, "checkpoints", f"{run_name}_epoch*.pth")),
        key=_epoch_key)
    finetune = os.path.join(run_dir, "weights", f"{run_name}_finetune.pth")
    if os.path.exists(finetune):
        ckpts.append(finetune)
    return ckpts


def main():
    args = parse_args()
    cfg = load_config(args.config)
    device = (args.device or cfg.device)
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
        logger.warning("CUDA 미사용 -> cpu")

    run_dir = os.path.join(cfg.output.root, args.run_name)
    class_to_idx = load_class_to_idx(os.path.join(run_dir, "class_to_idx.json"))
    class_names = [c for c, _ in sorted(class_to_idx.items(), key=lambda kv: kv[1])]

    input_size = tuple(cfg.model.input_size)
    # 학습과 동일한 분할을 재현하기 위해 동일 seed/val_split 사용.
    # train_transform 은 평가에 안 쓰이지만 인자로 필요하므로 그대로 전달.
    dummy_train_tf = build_train_transforms(input_size, aug=cfg.get("augment"))
    dark_eval_tf = build_dark_eval_transforms(
        input_size, brightness=args.brightness, gamma=args.gamma)

    _, val_ds = build_train_val_datasets(
        cfg.data.train_dir, class_to_idx, dummy_train_tf, dark_eval_tf,
        val_split=cfg.data.val_split, seed=cfg.data.seed)
    logger.info("dark proxy-val: %d장 (brightness=%.2f, gamma=%.2f)",
                len(val_ds), args.brightness, args.gamma)

    val_loader = DataLoader(val_ds, batch_size=cfg.train.batch_size,
                            num_workers=cfg.train.num_workers, shuffle=False,
                            pin_memory=True)

    ckpts = collect_checkpoints(run_dir, args.run_name)
    if not ckpts:
        raise RuntimeError(f"{run_dir} 에 평가할 체크포인트가 없습니다.")

    model = build_model(base=cfg.model.base, num_classes=len(class_names),
                        ratio=cfg.model.ratio, k_size=cfg.model.k_size,
                        pretrained=False).to(device)

    print(f"\n{'checkpoint':28s} {'dark-val acc':>12s} {'dark-val prec':>14s}")
    print("-" * 56)
    results = []
    for path in ckpts:
        model.load_state_dict(torch.load(path, map_location=device))
        out = evaluate_classifier(model, val_loader, device=device)
        name = os.path.basename(path).replace(".pth", "")
        results.append((name, out["accuracy"], out["precision"]))
        print(f"{name:28s} {out['accuracy']:>12.4f} {out['precision']:>14.4f}")

    best = max(results, key=lambda r: r[1])
    print("-" * 56)
    print(f"best (dark-val acc): {best[0]}  acc={best[1]:.4f}  prec={best[2]:.4f}")

    if args.save_best:
        import shutil
        src = next(p for p in ckpts
                   if os.path.basename(p).replace(".pth", "") == best[0])
        dst = os.path.join(run_dir, "weights", f"{args.run_name}_darkbest.pth")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(src, dst)
        print(f"\nbest 가중치 저장: {dst}  (원본: {os.path.basename(src)})")

    print("\n-> 이 체크포인트를 tools.test 로 최종 평가(실제 test_dir)하면 됨.")


if __name__ == "__main__":
    main()
