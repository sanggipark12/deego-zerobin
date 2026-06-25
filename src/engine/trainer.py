"""학습 엔진. deego-ai-v3 train_efficientnet.py 의 train() 로직을 모듈화.
차등 학습률 AdamW, 점진적 언프리징, ReduceLROnPlateau, focal loss,
early stopping, 체크포인트/리포트/플롯 저장을 포함한다."""
import itertools
import json
import os
from copy import deepcopy

import torch
import torch.nn as nn
import tqdm
from torch.optim.lr_scheduler import ReduceLROnPlateau

from ..losses.focal import FocalLoss
from ..utils.logging import get_logger
from ..utils.metrics import text_report, weighted_precision
from ..utils.plotting import plot_confusion_matrix, training_curve

logger = get_logger(__name__)


def freeze_except_batchnorm(module):
    for child in module.children():
        if isinstance(child, nn.BatchNorm2d):
            for param in child.parameters():
                param.requires_grad = True
        else:
            for param in child.parameters():
                param.requires_grad = False
            freeze_except_batchnorm(child)  # 재귀적으로 적용


class Trainer:
    def __init__(self, model, cfg, class_names, run_dir, device="cuda"):
        self.model = model.to(device)
        self.cfg = cfg
        self.class_names = class_names
        self.num_classes = len(class_names)
        self.device = device

        self.run_dir = run_dir
        self.dirs = {
            "weights": os.path.join(run_dir, "weights"),
            "checkpoints": os.path.join(run_dir, "checkpoints"),
            "records": os.path.join(run_dir, "records"),
            "plots": os.path.join(run_dir, "plots"),
        }
        for d in self.dirs.values():
            os.makedirs(d, exist_ok=True)

        self._build_optimizer()

    def _build_optimizer(self):
        m = self.model
        lr = self.cfg.train.lr
        wd = self.cfg.train.weight_decay

        # BatchNorm 계층은 freeze하지 않고 학습상태(train())를 유지하기
        freeze_except_batchnorm(m.features)

        # Validation Loss가 개선되지 않으면 학습률을 줄이는 전략
        # factor: 몇 퍼센트로 줄이는가
        self.optimizer = torch.optim.AdamW([
            {"params": m.classifier.parameters(), "lr": lr.classifier, "weight_decay": wd.classifier},
            {"params": m.eca.parameters(), "lr": lr.eca, "weight_decay": wd.eca},
            {"params": m.features[-1].parameters(), "lr": lr.last_block, "weight_decay": wd.last_block},
            {"params": itertools.chain(
                *(m.features[i].parameters() for i in range(len(m.features) - 1))),
             "lr": lr.backbone, "weight_decay": wd.backbone},
        ])
        self.scheduler = ReduceLROnPlateau(self.optimizer, mode="min",
                                           factor=0.5, patience=2)

        weights = torch.ones(self.num_classes, device=self.device)
        self.criterion = FocalLoss(alpha=weights, gamma=self.cfg.train.gamma)

    def _maybe_unfreeze(self, epoch):
        if epoch == self.cfg.train.unfreeze_last_at:
            for p in self.model.features[-1].parameters():
                p.requires_grad = True
            logger.info("epoch %d: features[-1] 언프리징", epoch)
        if epoch == self.cfg.train.unfreeze_all_at:
            for p in self.model.features.parameters():
                p.requires_grad = True
            logger.info("epoch %d: features 전체 언프리징", epoch)

    def _train_epoch(self, loader, epoch):
        self.model.train()
        train_loss = 0.0
        for data, label in tqdm.tqdm(loader, desc=f"[Train] Epoch {epoch+1}"):
            data, label = data.to(self.device), label.to(self.device)
            self.optimizer.zero_grad()
            preds = self.model(data)
            loss = self.criterion(preds, label)
            loss.backward()
            self.optimizer.step()
            train_loss += loss.item() * data.size(0)
        return train_loss / len(loader.dataset)

    @torch.no_grad()
    def _validate(self, loader):
        self.model.eval()
        val_loss = 0.0
        all_labels = []
        all_preds = []
        
        for data, label in loader:
            data, label = data.to(self.device), label.to(self.device)
            preds = self.model(data)
            val_loss += self.criterion(preds, label).item() * data.size(0)
            predicted = preds.argmax(1)
            all_labels.extend(label.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())
        if self.device == "cuda":
            torch.cuda.empty_cache()
        return val_loss / len(loader.dataset), all_labels, all_preds

    def fit(self, train_loader, val_loader, run_name):
        epochs = self.cfg.train.epochs
        patience = self.cfg.train.patience
        ckpt_every = self.cfg.train.checkpoint_every

        best_loss = float("inf")
        trigger_times = 0
        best_model_wts = deepcopy(self.model.state_dict())
        best_labels, best_preds = [], []

        hist = {"train_losses": [], "val_losses": [], "val_precisions": []}

        for epoch in range(epochs):
            self._maybe_unfreeze(epoch)
            avg_train_loss = self._train_epoch(train_loader, epoch)

            if epoch % ckpt_every == 0:
                torch.save(self.model.state_dict(),
                           os.path.join(self.dirs["checkpoints"],
                                        f"{run_name}_epoch{epoch}.pth"))

            avg_val_loss, labels, preds = self._validate(val_loader)
            val_prec = weighted_precision(labels, preds)
            self.scheduler.step(avg_val_loss)

            hist["train_losses"].append(avg_train_loss)
            hist["val_losses"].append(avg_val_loss)
            hist["val_precisions"].append(val_prec)

            logger.info("Epoch %d: Train=%.4f Val=%.4f Prec=%.4f LR=%.2e",
                        epoch + 1, avg_train_loss, avg_val_loss, val_prec,
                        self.scheduler.get_last_lr()[0])

            if avg_val_loss < best_loss:
                best_loss = avg_val_loss
                best_model_wts = deepcopy(self.model.state_dict())
                best_labels, best_preds = labels[:], preds[:]
                trigger_times = 0
            else:
                trigger_times += 1
                logger.info("개선 없음. Trigger %d/%d", trigger_times, patience)
                if trigger_times >= patience:
                    logger.info("Early stopping.")
                    break

        # best 모델 저장
        self.model.load_state_dict(best_model_wts)
        best_path = os.path.join(self.dirs["weights"], f"{run_name}_finetune.pth")
        torch.save(self.model.state_dict(), best_path)
        logger.info("best 모델 저장: %s", best_path)

        # 리포트 / 메트릭 / 플롯
        report = text_report(best_labels, best_preds, target_names=self.class_names)
        with open(os.path.join(self.dirs["records"],
                               f"{run_name}_classification_report.txt"),
                  "w", encoding="utf-8") as f:
            f.write(report)

        with open(os.path.join(self.dirs["records"], f"{run_name}_metrics.json"),
                  "w", encoding="utf-8") as f:
            json.dump(hist, f, ensure_ascii=False, indent=2)

        training_curve(hist, os.path.join(self.dirs["plots"],
                                          f"{run_name}_training_curve.png"))
        plot_confusion_matrix(best_labels, best_preds, self.class_names,
                              os.path.join(self.dirs["plots"],
                                           f"{run_name}_confusion_matrix.png"))
        return best_path
