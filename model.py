"""
model.py
══════════════════════════════════════════════════════════════════
Load pretrained model từ timm (PyTorch Image Models):
  https://github.com/huggingface/pytorch-image-models

Model mặc định: EfficientNet-B2 pretrained trên ImageNet.
Hỗ trợ switch sang ResNet, DenseNet, ViT, v.v.

Tại sao timm thay vì torchvision?
  • Nhiều kiến trúc hơn, weight cập nhật hơn
  • API nhất quán: timm.create_model(name, pretrained=True)
  • Hỗ trợ feature extraction dễ hơn
══════════════════════════════════════════════════════════════════
"""

import logging
from typing import Optional

import torch
import torch.nn as nn
import timm

import config as cfg

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────
#  1. Model factory
# ─────────────────────────────────────────────────────────────────

def create_model(model_name: str = cfg.MODEL_NAME,
                 num_classes: int = cfg.NUM_CLASSES,
                 pretrained: bool = cfg.PRETRAINED,
                 dropout: float = 0.3) -> nn.Module:
    """
    Tạo model từ timm với head classification mới.

    Quy trình:
    1. Load backbone pretrained từ timm (GitHub)
    2. Replace classifier head → num_classes=4
    3. Thêm Dropout trước head (regularization)

    Args:
        model_name: timm model name. Xem list:
                    timm.list_models("efficientnet*")
        dropout   : dropout rate trước fc layer

    Gợi ý model:
        "efficientnet_b2"    — cân bằng accuracy/speed
        "resnet18"           — nhanh, dễ debug
        "densenet121"        — tốt cho X-ray (literature)
        "convnext_small"     — state-of-the-art CNN
        "vit_small_patch16_224" — ViT nếu data đủ lớn
    """
    logger.info(f"Loading model: {model_name} (pretrained={pretrained})")

    try:
        # timm tự lấy weight từ HuggingFace Hub (GitHub backend)
        model = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,          # feature extractor mode (remove head)
            drop_rate=dropout,
        )
    except Exception as e:
        logger.error(f"Không load được model '{model_name}': {e}")
        logger.error("Chạy: pip install timm --upgrade")
        raise

    # Lấy feature dimension từ model
    feat_dim = model.num_features
    logger.info(f"Feature dim: {feat_dim}")

    # Wrap với custom head
    model = ModelWithHead(model, feat_dim, num_classes, dropout)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    n_trainable = sum(p.numel() for p in model.parameters()
                      if p.requires_grad) / 1e6
    logger.info(f"Tổng params: {n_params:.1f}M, trainable: {n_trainable:.1f}M")

    return model


class ModelWithHead(nn.Module):
    """
    Backbone (timm) + Classification Head.

    Head:
      AdaptiveAvgPool → Flatten → Dropout → FC(num_classes)

    Tại sao không dùng num_classes trực tiếp trong timm.create_model?
    → Để dễ dàng:
      (a) Fine-tune từng phần (freeze backbone)
      (b) Thêm attention / multi-scale features sau này
    """

    def __init__(self, backbone: nn.Module,
                 feat_dim: int,
                 num_classes: int,
                 dropout: float = 0.3):
        super().__init__()
        self.backbone    = backbone
        self.dropout     = nn.Dropout(dropout)
        self.classifier  = nn.Linear(feat_dim, num_classes)

        # Initialize classifier head (xavier)
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)     # (B, feat_dim)
        features = self.dropout(features)
        logits   = self.classifier(features)   # (B, num_classes)
        return logits

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Trả về feature vector (trước classifier) — dùng cho visualization."""
        return self.backbone(x)


# ─────────────────────────────────────────────────────────────────
#  2. Fine-tuning strategy
# ─────────────────────────────────────────────────────────────────

def freeze_backbone(model: ModelWithHead) -> None:
    """
    Freeze toàn bộ backbone, chỉ train classifier head.
    Dùng cho phase 1 của training (warm-up head).
    """
    for param in model.backbone.parameters():
        param.requires_grad = False
    for param in model.classifier.parameters():
        param.requires_grad = True
    n_frozen = sum(1 for p in model.backbone.parameters())
    logger.info(f"Frozen backbone ({n_frozen} param groups). Training head only.")


def unfreeze_backbone(model: ModelWithHead,
                       unfreeze_last_n_blocks: Optional[int] = None) -> None:
    """
    Unfreeze backbone (hoặc chỉ N blocks cuối).

    Args:
        unfreeze_last_n_blocks: None → unfreeze tất cả
                                n   → chỉ unfreeze n blocks cuối
    """
    if unfreeze_last_n_blocks is None:
        for param in model.backbone.parameters():
            param.requires_grad = True
        logger.info("Unfreeze toàn bộ backbone.")
    else:
        # Lấy danh sách blocks (specific to EfficientNet/ResNet)
        blocks = list(model.backbone.children())
        n_blocks = len(blocks)
        start = max(0, n_blocks - unfreeze_last_n_blocks)

        # Freeze tất cả trước
        for param in model.backbone.parameters():
            param.requires_grad = False

        # Unfreeze từ block start
        for block in blocks[start:]:
            for param in block.parameters():
                param.requires_grad = True

        n_trainable = sum(p.numel() for p in model.parameters()
                          if p.requires_grad) / 1e6
        logger.info(f"Unfreeze {unfreeze_last_n_blocks} blocks cuối. "
                    f"Trainable: {n_trainable:.1f}M params")


# ─────────────────────────────────────────────────────────────────
#  3. Utilities
# ─────────────────────────────────────────────────────────────────

def save_checkpoint(model: nn.Module,
                    optimizer: torch.optim.Optimizer,
                    epoch: int,
                    val_loss: float,
                    val_acc: float,
                    path: str) -> None:
    torch.save({
        "epoch":      epoch,
        "model_state": model.state_dict(),
        "optim_state": optimizer.state_dict(),
        "val_loss":   val_loss,
        "val_acc":    val_acc,
    }, path)
    logger.info(f"Checkpoint lưu: {path} (epoch={epoch}, val_acc={val_acc:.4f})")


def load_checkpoint(model: nn.Module,
                    path: str,
                    optimizer: Optional[torch.optim.Optimizer] = None,
                    device: str = "cpu") -> dict:
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    if optimizer and "optim_state" in ckpt:
        optimizer.load_state_dict(ckpt["optim_state"])
    logger.info(f"Loaded checkpoint: epoch={ckpt.get('epoch')}, "
                f"val_acc={ckpt.get('val_acc'):.4f}")
    return ckpt


def list_available_models(pattern: str = "*") -> None:
    """In danh sách model timm theo pattern."""
    models = timm.list_models(pattern)
    print(f"\nModel timm khớp '{pattern}':")
    for m in models[:30]:
        print(f"  {m}")
    if len(models) > 30:
        print(f"  ... và {len(models)-30} model khác")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Test tạo model
    model = create_model("efficientnet_b4", num_classes=4, pretrained=False)
    x = torch.randn(2, 3, 224, 224)
    out = model(x)
    print(f"\nOutput shape: {out.shape}")   # (2, 4)

    # Demo fine-tuning phases
    freeze_backbone(model)
    unfreeze_backbone(model, unfreeze_last_n_blocks=3)
