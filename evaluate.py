"""
evaluate.py
══════════════════════════════════════════════════════════════════
Đánh giá model chi tiết:
  • Classification report (precision, recall, F1 per class)
  • Confusion matrix (heatmap)
  • ROC curves per class (OvR)
  • Grad-CAM visualization để kiểm tra model xem đúng vùng không
══════════════════════════════════════════════════════════════════
"""

import os
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (classification_report, confusion_matrix,
                               roc_curve, auc)
from sklearn.preprocessing import label_binarize
from tqdm import tqdm

import config as cfg
from model import create_model, load_checkpoint

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────
#  1. Inference pass
# ─────────────────────────────────────────────────────────────────

@torch.no_grad()
def get_predictions(model: nn.Module,
                    loader: torch.utils.data.DataLoader,
                    device: torch.device):
    """
    Chạy inference trên toàn bộ loader.
    Trả về (y_true, y_pred, y_prob).
    """
    model.eval()
    all_labels = []
    all_preds  = []
    all_probs  = []   # softmax probabilities

    for imgs, labels in tqdm(loader, desc="Inference"):
        imgs = imgs.to(device)
        logits = model(imgs)
        probs  = F.softmax(logits, dim=1).cpu().numpy()
        preds  = logits.argmax(dim=1).cpu().numpy()

        all_labels.extend(labels.numpy())
        all_preds.extend(preds)
        all_probs.extend(probs)

    return (np.array(all_labels),
            np.array(all_preds),
            np.array(all_probs))


# ─────────────────────────────────────────────────────────────────
#  2. Classification report
# ─────────────────────────────────────────────────────────────────

def print_classification_report(y_true, y_pred):
    label_names = [cfg.LABEL_NAMES[i] for i in range(cfg.NUM_CLASSES)]
    report = classification_report(
        y_true, y_pred,
        target_names=label_names,
        digits=4
    )
    print("\n" + "="*60)
    print("CLASSIFICATION REPORT")
    print("="*60)
    print(report)
    return report


# ─────────────────────────────────────────────────────────────────
#  3. Confusion matrix
# ─────────────────────────────────────────────────────────────────

def plot_confusion_matrix(y_true, y_pred, save_path=None):
    label_names = [cfg.LABEL_NAMES[i] for i in range(cfg.NUM_CLASSES)]
    cm = confusion_matrix(y_true, y_pred)

    # Normalize
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, data, title, fmt in zip(
            axes,
            [cm, cm_norm],
            ["Confusion Matrix (Counts)", "Confusion Matrix (Normalized)"],
            ["d", ".2f"]):
        sns.heatmap(
            data, annot=True, fmt=fmt,
            xticklabels=label_names, yticklabels=label_names,
            cmap="Blues", ax=ax, linewidths=0.5
        )
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("Predicted", fontsize=11)
        ax.set_ylabel("True",      fontsize=11)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Confusion matrix lưu: {save_path}")
    plt.show()


# ─────────────────────────────────────────────────────────────────
#  4. ROC curves
# ─────────────────────────────────────────────────────────────────

def plot_roc_curves(y_true, y_prob, save_path=None):
    """
    Vẽ ROC curve cho mỗi class (One-vs-Rest).
    Quan trọng với medical imaging: ta muốn AUC cao cho cancer class.
    """
    label_names = [cfg.LABEL_NAMES[i] for i in range(cfg.NUM_CLASSES)]
    y_bin = label_binarize(y_true, classes=list(range(cfg.NUM_CLASSES)))

    colors = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12"]

    fig, ax = plt.subplots(figsize=(8, 6))

    for i, (name, color) in enumerate(zip(label_names, colors)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, lw=2,
                label=f"{name} (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate",  fontsize=12)
    ax.set_title("ROC Curves (One-vs-Rest)", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"ROC curves lưu: {save_path}")
    plt.show()


# ─────────────────────────────────────────────────────────────────
#  5. Grad-CAM
# ─────────────────────────────────────────────────────────────────

class GradCAM:
    """
    Gradient-weighted Class Activation Maps.
    Dùng để visualize vùng model tập trung khi dự đoán.

    Với medical imaging: cực kỳ quan trọng để kiểm tra
    model có thực sự nhìn vào nodule/phổi hay không.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model       = model
        self.target_layer = target_layer
        self.gradients   = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(self, img_tensor: torch.Tensor,
                 class_idx: int = None) -> np.ndarray:
        """
        Args:
            img_tensor: (1, 3, H, W) đã normalize
            class_idx : None → dùng predicted class

        Returns:
            cam : (H, W) float [0,1] — heatmap
        """
        self.model.eval()
        img_tensor.requires_grad = True

        output = self.model(img_tensor)

        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        self.model.zero_grad()
        output[0, class_idx].backward()

        # Global average pooling của gradients
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # (1, 1, h, w)
        cam = F.relu(cam)
        cam = cam.squeeze().cpu().numpy()

        # Normalize [0, 1]
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()

        return cam, class_idx


def get_last_conv_layer(model):
    """
    Tìm conv layer cuối cùng của backbone.
    Dùng cho Grad-CAM.
    """
    # Với EfficientNet trong timm
    backbone = model.backbone
    last_conv = None
    for module in backbone.modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
    return last_conv


def visualize_gradcam(model, img_tensor, label_true, device,
                      save_path=None):
    """
    Visualize Grad-CAM overlay lên ảnh gốc.
    """
    import cv2
    from dataset import numpy_to_3channel

    target_layer = get_last_conv_layer(model)
    if target_layer is None:
        logger.warning("Không tìm thấy conv layer cho Grad-CAM")
        return

    cam_generator = GradCAM(model, target_layer)
    img_tensor = img_tensor.to(device).unsqueeze(0)

    cam, pred_class = cam_generator.generate(img_tensor)

    # Resize CAM → IMG_SIZE
    cam_resized = cv2.resize(cam, (cfg.IMG_SIZE, cfg.IMG_SIZE))
    heatmap = cv2.applyColorMap(
        (cam_resized * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    # Denormalize ảnh gốc
    img_np = img_tensor.squeeze(0).detach().cpu().numpy()
    img_np = (img_np * 0.5 + 0.5).clip(0, 1)     # reverse normalize
    img_np = (img_np.transpose(1, 2, 0) * 255).astype(np.uint8)

    overlay = (0.5 * img_np + 0.5 * heatmap).astype(np.uint8)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(img_np[:, :, 0], cmap="gray")
    axes[0].set_title("Original")
    axes[1].imshow(heatmap)
    axes[1].set_title("Grad-CAM")
    axes[2].imshow(overlay)
    axes[2].set_title(
        f"Overlay\nTrue: {cfg.LABEL_NAMES[label_true]} | "
        f"Pred: {cfg.LABEL_NAMES[pred_class]}")

    for ax in axes:
        ax.axis("off")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


# ─────────────────────────────────────────────────────────────────
#  6. Main eval function
# ─────────────────────────────────────────────────────────────────

def evaluate(checkpoint_path: str = None, save_dir: str = cfg.OUTPUT_DIR):
    os.makedirs(save_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Evaluating on device: {device}")

    # Load model
    model = create_model().to(device)
    if checkpoint_path:
        load_checkpoint(model, checkpoint_path, device=str(device))
    else:
        best_ckpt = os.path.join(cfg.CHECKPOINT_DIR, "best.pth")
        if os.path.exists(best_ckpt):
            load_checkpoint(model, best_ckpt, device=str(device))

    # Load data
    from dataset import build_all_samples, split_samples, make_dataloaders
    all_samples = build_all_samples()
    _, _, test_s = split_samples(all_samples)
    _, _, test_loader = make_dataloaders([], [], test_s, use_weighted_sampler=False)

    # Inference
    y_true, y_pred, y_prob = get_predictions(model, test_loader, device)

    # Reports
    print_classification_report(y_true, y_pred)

    plot_confusion_matrix(y_true, y_pred,
        save_path=os.path.join(save_dir, "confusion_matrix.png"))

    plot_roc_curves(y_true, y_prob,
        save_path=os.path.join(save_dir, "roc_curves.png"))

    # Grad-CAM on a few samples
    logger.info("Generating Grad-CAM visualizations...")
    from dataset import LungDataset, get_val_transform
    test_ds = LungDataset(test_s, transform=get_val_transform())

    for i in range(min(4, len(test_ds))):
        img_t, lbl = test_ds[i]
        visualize_gradcam(
            model, img_t, lbl, device,
            save_path=os.path.join(save_dir, f"gradcam_{i}.png"))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    evaluate()
