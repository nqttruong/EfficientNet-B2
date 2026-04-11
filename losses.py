"""
losses.py — Focal Loss cho imbalanced medical dataset.

Focal Loss giải quyết 2 vấn đề:
  1. Class imbalance: down-weight easy examples
  2. Hard example mining: tập trung vào case khó (cancer vs benign)

FL(p) = -alpha * (1-p)^gamma * log(p)
  gamma=2: standard focal loss
  alpha  : class weights
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0,
                 weight: torch.Tensor = None,
                 label_smoothing: float = 0.1):
        super().__init__()
        self.gamma           = gamma
        self.weight          = weight
        self.label_smoothing = label_smoothing

    def forward(self, inputs: torch.Tensor,
                targets: torch.Tensor) -> torch.Tensor:
        # Cross entropy với label smoothing
        ce_loss = F.cross_entropy(
            inputs, targets,
            weight=self.weight,
            label_smoothing=self.label_smoothing,
            reduction='none')

        # Focal weight: (1 - pt)^gamma
        pt      = torch.exp(-ce_loss)
        focal_w = (1 - pt) ** self.gamma

        return (focal_w * ce_loss).mean()
