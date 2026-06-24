"""학습 곡선 / 혼동행렬 시각화 (deego-ai-v3 plotting.py 계승, 클래스명 인자화)."""
import matplotlib

matplotlib.use("Agg")  # 헤드리스 환경 대응
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix


def training_curve(metrics, save_path):
    """metrics: {'train_losses', 'val_losses', 'val_precisions'} 리스트들."""
    train_losses = metrics["train_losses"]
    val_losses = metrics["val_losses"]
    val_precisions = metrics["val_precisions"]

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss Over Epochs")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(val_precisions, label="Validation Precision", color="green")
    plt.xlabel("Epoch")
    plt.ylabel("Precision")
    plt.title("Validation Precision Over Epochs")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"그래프가 저장되었습니다: {save_path}")


def plot_confusion_matrix(labels, preds, class_names, save_path):
    cm = confusion_matrix(labels, preds, labels=list(range(len(class_names))))

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"그래프가 저장되었습니다: {save_path}")
