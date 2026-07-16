"""
train.py
══════════════════════════════════════════════════════════════════
Training pipeline với:
  • 2-phase fine-tuning (warm-up head → full fine-tune)
  • Class-weighted CrossEntropy
  • CosineAnnealing LR scheduler
  • Early stopping
  • TensorBoard logging
  • Gradient clipping
══════════════════════════════════════════════════════════════════
"""

import os
import logging
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

import config as cfg
from dataset import build_all_samples, split_samples, make_dataloaders
from model import (create_model, freeze_backbone, unfreeze_backbone,
                   save_checkpoint, load_checkpoint)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(cfg.LOG_DIR, "train.log")),
    ],
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────
#  1. Metrics
# ─────────────────────────────────────────────────────────────────

class AverageMeter:
    def __init__(self): self.reset()
    def reset(self):
        self.val = self.avg = self.sum = self.count = 0
    def update(self, val, n=1):
        self.val   = val
        self.sum  += val * n
        self.count += n
        self.avg   = self.sum / self.count


def accuracy(outputs: torch.Tensor, labels: torch.Tensor) -> float:
    preds = outputs.argmax(dim=1)
    return (preds == labels).float().mean().item()


# ─────────────────────────────────────────────────────────────────
#  2. One epoch
# ─────────────────────────────────────────────────────────────────

import numpy as np

def mixup_data(x, y, alpha=0.2):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1
    idx = torch.randperm(x.size(0)).to(x.device)
    mixed_x = lam * x + (1 - lam) * x[idx]
    return mixed_x, y, y[idx], lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

def train_one_epoch(model, loader, optimizer,
                    criterion, device, epoch, writer):
    model.train()
    loss_meter = AverageMeter()
    acc_meter  = AverageMeter()

    pbar = tqdm(loader, desc=f"Epoch {epoch} [TRAIN]", leave=False)
    for step, (imgs, labels) in enumerate(pbar):
        imgs   = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        imgs, y_a, y_b, lam = mixup_data(imgs, labels)
        outputs = model(imgs)
        loss    = mixup_criterion(criterion, outputs, y_a, y_b, lam)
        loss.backward()

        # Gradient clipping
        nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP)
        optimizer.step()

        bs = imgs.size(0)
        loss_meter.update(loss.item(), bs)
        acc_meter.update(accuracy(outputs, labels), bs)

        pbar.set_postfix(loss=f"{loss_meter.avg:.4f}",
                         acc=f"{acc_meter.avg:.4f}")

        # TensorBoard step-level log
        global_step = epoch * len(loader) + step
        writer.add_scalar("train/step_loss", loss.item(), global_step)

    return loss_meter.avg, acc_meter.avg


@torch.no_grad()
def validate(model, loader, criterion, device, epoch, writer, phase="val"):
    model.eval()
    loss_meter = AverageMeter()
    acc_meter  = AverageMeter()

    all_preds  = []
    all_labels = []

    for imgs, labels in tqdm(loader, desc=f"Epoch {epoch} [{phase.upper()}]",
                              leave=False):
        imgs   = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(imgs)
        loss    = criterion(outputs, labels)

        bs = imgs.size(0)
        loss_meter.update(loss.item(), bs)
        acc_meter.update(accuracy(outputs, labels), bs)

        all_preds.extend(outputs.argmax(dim=1).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    return loss_meter.avg, acc_meter.avg, all_preds, all_labels


# ─────────────────────────────────────────────────────────────────
#  3. Early stopping
# ─────────────────────────────────────────────────────────────────

class EarlyStopping:
    def __init__(self, patience=cfg.PATIENCE, mode="max"):
        """mode: 'max' → higher is better (acc), 'min' → lower (loss)"""
        self.patience   = patience
        self.mode       = mode
        self.best_score = None
        self.counter    = 0
        self.stop       = False

    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
            return False

        improved = (score > self.best_score) if self.mode == "max" \
                   else (score < self.best_score)

        if improved:
            self.best_score = score
            self.counter    = 0
        else:
            self.counter += 1
            logger.info(f"EarlyStopping: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.stop = True

        return self.stop


# ─────────────────────────────────────────────────────────────────
#  4. Main training function
# ─────────────────────────────────────────────────────────────────

def train(
    resume_ckpt: str = None,
    use_luna:    bool = True,
    use_nih:     bool = True,
    use_shenzhen: bool = True,
    phase1_epochs: int = 5,    # freeze backbone, train head only
    phase2_epochs: int = None, # unfreeze all, continue training
):
    """
    2-phase training:
      Phase 1: freeze backbone → train chỉ classifier head
               (tránh destroy pretrained weights với LR cao)
      Phase 2: unfreeze toàn bộ → fine-tune với LR thấp hơn

    Args:
        phase1_epochs: số epoch warm-up head
        phase2_epochs: số epoch fine-tune (None → cfg.NUM_EPOCHS - phase1_epochs)
    """
    if phase2_epochs is None:
        phase2_epochs = cfg.NUM_EPOCHS - phase1_epochs

    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps"  if torch.backends.mps.is_available() else
                          "cpu")
    logger.info(f"Device: {device}")

    # ── 1. Data ────────────────────────────────────────────────────
    logger.info("Xây dựng dataset...")
    all_samples = build_all_samples(
        use_luna=use_luna,
        use_nih=use_nih,
        use_shenzhen=use_shenzhen,
    )

    if not all_samples:
        logger.error("Không có data! Kiểm tra đường dẫn trong config.py")
        return

    train_s, val_s, test_s = split_samples(all_samples)
    train_loader, val_loader, test_loader = make_dataloaders(
        train_s, val_s, test_s, use_weighted_sampler=True)

    # ── 2. Model ───────────────────────────────────────────────────
    model = create_model().to(device)

    # ── 3. Loss với class weights ──────────────────────────────────
    class_weights = torch.tensor(cfg.CLASS_WEIGHTS, dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    # label_smoothing=0.1: tránh overfit, đặc biệt hữu ích với dataset nhỏ

    # ── 4. TensorBoard ─────────────────────────────────────────────
    writer = SummaryWriter(log_dir=cfg.LOG_DIR)

    # ── 5. Resume checkpoint ───────────────────────────────────────
    start_epoch = 0
    best_val_acc = 0.0

    if resume_ckpt and os.path.exists(resume_ckpt):
        optimizer_tmp = torch.optim.Adam(model.parameters())
        ckpt = load_checkpoint(model, resume_ckpt, optimizer_tmp, device)
        start_epoch  = ckpt.get("epoch", 0) + 1
        best_val_acc = ckpt.get("val_acc", 0.0)
        logger.info(f"Resume từ epoch {start_epoch}")

    # ══════════════════════════════════════════════════════════════
    #  PHASE 1: Warm-up head (backbone frozen)
    # ══════════════════════════════════════════════════════════════
    logger.info(f"\n{'='*50}")
    logger.info(f"PHASE 1: Warm-up head ({phase1_epochs} epochs)")
    logger.info(f"{'='*50}")

    freeze_backbone(model)
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg.LR * 5,           # LR cao hơn cho head
        weight_decay=cfg.WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=phase1_epochs, eta_min=cfg.LR_MIN)
    early_stop = EarlyStopping(patience=cfg.PATIENCE, mode="max")

    for epoch in range(phase1_epochs):
        t0 = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device, epoch, writer)
        val_loss, val_acc, _, _ = validate(
            model, val_loader, criterion, device, epoch, writer)

        scheduler.step()
        elapsed = time.time() - t0
        lr_now  = optimizer.param_groups[0]["lr"]

        logger.info(
            f"[P1] Epoch {epoch:3d} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
            f"lr={lr_now:.2e} | {elapsed:.0f}s"
        )

        writer.add_scalars("phase1/loss", {"train": train_loss, "val": val_loss}, epoch)
        writer.add_scalars("phase1/acc",  {"train": train_acc,  "val": val_acc},  epoch)
        writer.add_scalar("lr", lr_now, epoch)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(model, optimizer, epoch, val_loss, val_acc,
                            os.path.join(cfg.CHECKPOINT_DIR, "best.pth"))

        if early_stop(val_acc):
            logger.info("Early stopping triggered (Phase 1)")
            break

    # ══════════════════════════════════════════════════════════════
    #  PHASE 2: Full fine-tuning
    # ══════════════════════════════════════════════════════════════
    logger.info(f"\n{'='*50}")
    logger.info(f"PHASE 2: Full fine-tune ({phase2_epochs} epochs)")
    logger.info(f"{'='*50}")

    unfreeze_backbone(model)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.LR,                  # LR thấp hơn cho full model
        weight_decay=cfg.WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=cfg.LR_MIN)
    early_stop = EarlyStopping(patience=cfg.PATIENCE, mode="max")

    for epoch in range(phase2_epochs):
        global_epoch = phase1_epochs + epoch
        t0 = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device, global_epoch, writer)
        val_loss, val_acc, _, _ = validate(
            model, val_loader, criterion, device, global_epoch, writer)

        scheduler.step(epoch)
        elapsed = time.time() - t0
        lr_now  = optimizer.param_groups[0]["lr"]

        logger.info(
            f"[P2] Epoch {global_epoch:3d} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
            f"lr={lr_now:.2e} | {elapsed:.0f}s"
        )

        writer.add_scalars("phase2/loss", {"train": train_loss, "val": val_loss}, global_epoch)
        writer.add_scalars("phase2/acc",  {"train": train_acc,  "val": val_acc},  global_epoch)
        writer.add_scalar("lr", lr_now, global_epoch)

        # Lưu checkpoint định kỳ
        if (epoch + 1) % 5 == 0:
            save_checkpoint(
                model, optimizer, global_epoch, val_loss, val_acc,
                os.path.join(cfg.CHECKPOINT_DIR, f"epoch_{global_epoch}.pth"))

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(
                model, optimizer, global_epoch, val_loss, val_acc,
                os.path.join(cfg.CHECKPOINT_DIR, "best.pth"))
            logger.info(f"  ✓ Best model updated: val_acc={best_val_acc:.4f}")

        if early_stop(val_acc):
            logger.info("Early stopping triggered (Phase 2)")
            break

    # ── Final eval trên test set ────────────────────────────────────
    logger.info("\n── Final Test Evaluation ──")
    best_ckpt = os.path.join(cfg.CHECKPOINT_DIR, "best.pth")
    if os.path.exists(best_ckpt):
        load_checkpoint(model, best_ckpt, device=str(device))

    test_loss, test_acc, preds, labels = validate(
        model, test_loader, criterion, device, 0, writer, phase="test")
    logger.info(f"Test loss={test_loss:.4f}, Test acc={test_acc:.4f}")

    # Classification report
    from sklearn.metrics import classification_report
    label_names = [cfg.LABEL_NAMES[i] for i in range(cfg.NUM_CLASSES)]
    report = classification_report(labels, preds, target_names=label_names, digits=4)
    logger.info(f"\n{report}")

    writer.close()
    return model


# ─────────────────────────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume",    type=str,  default=None)
    parser.add_argument("--no-luna",   action="store_true")
    parser.add_argument("--no-nih",    action="store_true")
    parser.add_argument("--no-shenzhen", action="store_true")
    parser.add_argument("--phase1",    type=int,  default=5)
    parser.add_argument("--phase2",    type=int,  default=None)
    args = parser.parse_args()

    train(
        resume_ckpt   = args.resume,
        use_luna      = not args.no_luna,
        use_nih       = not args.no_nih,
        use_shenzhen  = not args.no_shenzhen,
        phase1_epochs = args.phase1,
        phase2_epochs = args.phase2,
    )
