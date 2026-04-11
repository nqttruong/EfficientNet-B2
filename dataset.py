"""
dataset.py
══════════════════════════════════════════════════════════════════
Gộp tất cả sources → một unified Dataset:
  • Augmentation (albumentations) cho training
  • Weighted sampling để xử lý class imbalance
  • Split train/val/test reproducible
══════════════════════════════════════════════════════════════════
"""

import os
import logging
from typing import List, Tuple, Optional, Dict

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import train_test_split

import config as cfg

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────
#  1. Augmentation pipelines
# ─────────────────────────────────────────────────────────────────

def get_train_transform(heavy: bool = False) -> A.Compose:
    """
    heavy=False : augmentation chuẩn cho infection/normal (X-ray)
    heavy=True  : augmentation mạnh hơn cho cancer/benign (CT slice, ít data)
    """
    rotate_limit = 30 if heavy else cfg.AUG_ROTATE
    brightness   = 0.3 if heavy else cfg.AUG_BRIGHTNESS
    contrast     = 0.3 if heavy else cfg.AUG_CONTRAST
    elastic_p    = 0.5 if heavy else cfg.AUG_ELASTIC_P

    return A.Compose([
        A.Resize(cfg.IMG_SIZE, cfg.IMG_SIZE),

        # Geometric
        A.HorizontalFlip(p=cfg.AUG_HFLIP_P),
        A.Rotate(limit=rotate_limit, p=0.7, border_mode=0),
        A.Affine(
            translate_percent=0.05, scale=(0.9, 1.1),
            p=0.3, mode=0),

        # Intensity
        A.RandomBrightnessContrast(
            brightness_limit=brightness,
            contrast_limit=contrast,
            p=0.6),
        A.GaussNoise(p=0.3),
        A.GaussianBlur(blur_limit=(1, 3), p=0.2),

        # Elastic
        A.ElasticTransform(alpha=30, sigma=5, p=elastic_p),

        # GridDistortion: thêm robustness (chỉ dùng khi heavy)
        *([ A.GridDistortion(p=0.3) ] if heavy else []),

        # Coarse Dropout
        A.CoarseDropout(
            num_holes_range=(1, 6) if heavy else (1, 4),
            hole_height_range=(10, 30) if heavy else (10, 20),
            hole_width_range=(10, 30) if heavy else (10, 20),
            fill=0, p=0.3 if heavy else 0.2),

        # Normalize + ToTensor
        A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ToTensorV2(),
    ])


def get_val_transform() -> A.Compose:
    """
    Val/Test: resize lớn hơn, crop center, normalize.
    """
    return A.Compose([
        A.Resize(cfg.IMG_SIZE, cfg.IMG_SIZE),
        A.Normalize(mean=[0.5, 0.5, 0.5],
                    std=[0.5, 0.5, 0.5]),
        ToTensorV2(),
    ])


def numpy_to_3channel(img: np.ndarray) -> np.ndarray:
    """
    (H, W) uint8 → (H, W, 3) uint8
    Albumentations và pretrained models cần 3 channels.
    """
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    elif img.ndim == 3 and img.shape[2] == 1:
        img = np.concatenate([img, img, img], axis=-1)
    return img.astype(np.uint8)


# ─────────────────────────────────────────────────────────────────
#  2. Dataset class
# ─────────────────────────────────────────────────────────────────

class LungDataset(Dataset):
    """
    Unified dataset cho lung classification.

    samples: List of (np.ndarray HxW uint8, label_str)
    """

    def __init__(self,
                 samples: List[Tuple[np.ndarray, str]],
                 transform: Optional[A.Compose] = None,
                 label_map: Dict[str, int] = cfg.LABEL_MAP,
                 is_train: bool = False):
        self.samples   = samples
        self.transform = transform
        self.label_map = label_map
        self.is_train  = is_train

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img, label_str = self.samples[idx]

        # Đảm bảo 3 channel
        img = numpy_to_3channel(img)

        # Dùng heavy augmentation cho class ít data (chỉ khi train)
        if self.transform:
            if self.is_train and label_str in ["cancer", "benign"]:
                augmented = get_train_transform(heavy=True)(image=img)
            else:
                augmented = self.transform(image=img)
            img = augmented["image"]
        else:
            img = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0

        label = self.label_map[label_str]
        return img, label

    def get_labels(self) -> List[int]:
        """Trả về toàn bộ labels (dùng cho WeightedSampler)."""
        return [self.label_map[s[1]] for s in self.samples]

    def class_counts(self) -> Dict[str, int]:
        counts = {k: 0 for k in self.label_map}
        for _, label_str in self.samples:
            counts[label_str] += 1
        return counts


# ─────────────────────────────────────────────────────────────────
#  3. Data splitting
# ─────────────────────────────────────────────────────────────────

def split_samples(
        samples: List[Tuple[np.ndarray, str]],
        train_ratio: float = cfg.TRAIN_RATIO,
        val_ratio:   float = cfg.VAL_RATIO,
        seed:        int   = cfg.RANDOM_SEED,
) -> Tuple[List, List, List]:
    """
    Chia dataset thành train / val / test.
    Stratified để đảm bảo tỉ lệ label đồng đều.
    """
    labels = [s[1] for s in samples]

    # Train | (val + test)
    train, temp, y_train, y_temp = train_test_split(
        samples, labels,
        test_size=(1 - train_ratio),
        stratify=labels,
        random_state=seed
    )

    # Val | Test từ phần còn lại
    val_ratio_adj = val_ratio / (val_ratio + cfg.TEST_RATIO)
    val, test, _, _ = train_test_split(
        temp, y_temp,
        test_size=(1 - val_ratio_adj),
        stratify=y_temp,
        random_state=seed
    )

    logger.info(f"Split: train={len(train)}, val={len(val)}, test={len(test)}")
    return train, val, test


# ─────────────────────────────────────────────────────────────────
#  4. Weighted sampler
# ─────────────────────────────────────────────────────────────────

def make_weighted_sampler(dataset: LungDataset) -> WeightedRandomSampler:
    """
    Tạo WeightedRandomSampler để cân bằng class trong mỗi batch.

    Cách tính weight mỗi sample:
      w_i = 1 / count(class_i)

    Kết hợp với class_weights trong loss → double protection cho cancer class.
    """
    labels = dataset.get_labels()
    class_sample_counts = np.bincount(labels, minlength=cfg.NUM_CLASSES)

    # Tránh chia 0
    class_sample_counts = np.where(
        class_sample_counts == 0, 1, class_sample_counts)

    weights_per_class = 1.0 / class_sample_counts
    sample_weights = torch.tensor(
        [weights_per_class[l] for l in labels], dtype=torch.float64)

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )
    logger.info(f"WeightedSampler: class counts = {dict(zip(cfg.LABEL_MAP.keys(), class_sample_counts))}")
    return sampler


# ─────────────────────────────────────────────────────────────────
#  5. DataLoader factory
# ─────────────────────────────────────────────────────────────────

def make_dataloaders(
        train_samples: List,
        val_samples:   List,
        test_samples:  List,
        use_weighted_sampler: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Tạo train / val / test DataLoader.
    """
    train_ds = LungDataset(train_samples, transform=get_train_transform(), is_train=True)
    val_ds   = LungDataset(val_samples,   transform=get_val_transform())
    test_ds  = LungDataset(test_samples,  transform=get_val_transform())

    # Log class distribution
    for name, ds in [("Train", train_ds), ("Val", val_ds), ("Test", test_ds)]:
        counts = ds.class_counts()
        logger.info(f"{name} set: {counts}")

    # Train loader: dùng WeightedSampler hoặc shuffle
    if len(train_samples) == 0:
        train_loader = DataLoader(train_ds, batch_size=cfg.BATCH_SIZE)
    elif use_weighted_sampler:
        sampler = make_weighted_sampler(train_ds)
        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.BATCH_SIZE,
            sampler=sampler,
            num_workers=cfg.NUM_WORKERS,
            pin_memory=cfg.PIN_MEMORY,
            drop_last=True,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.BATCH_SIZE,
            shuffle=True,
            num_workers=cfg.NUM_WORKERS,
            pin_memory=cfg.PIN_MEMORY,
            drop_last=True,
        )

    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.BATCH_SIZE,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=cfg.PIN_MEMORY,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.BATCH_SIZE,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=cfg.PIN_MEMORY,
    )

    return train_loader, val_loader, test_loader


# ─────────────────────────────────────────────────────────────────
#  6. Build toàn bộ dataset từ tất cả sources
# ─────────────────────────────────────────────────────────────────

def build_all_samples(
        use_luna:     bool = True,
        use_nih:      bool = True,
        use_shenzhen: bool = True,
        nih_max_per_class: Optional[int] = 5000,
        luna_force_rebuild: bool = False,
        nih_force_rebuild:  bool = False,
        shenzhen_force_rebuild: bool = False,
) -> List[Tuple[np.ndarray, str]]:
    """
    Gộp tất cả sources và trả về unified sample list.
    """
    from luna_processor import LUNAProcessor
    from nih_processor import NIHProcessor
    from shenzhen_processor import ShenzhenProcessor

    all_samples = []

    if use_luna:
        logger.info("── Xử lý LUNA16 ──")
        luna = LUNAProcessor()
        luna_samples = luna.process_all(force_rebuild=luna_force_rebuild)
        all_samples.extend(luna_samples)
        logger.info(f"LUNA16: {len(luna_samples)} samples")

    if use_nih:
        logger.info("── Xử lý NIH ChestXray ──")
        nih = NIHProcessor(max_per_class=nih_max_per_class)
        nih_samples = nih.process_all(force_rebuild=nih_force_rebuild)
        all_samples.extend(nih_samples)
        logger.info(f"NIH: {len(nih_samples)} samples")

    if use_shenzhen:
        logger.info("── Xử lý Shenzhen ──")
        szh = ShenzhenProcessor()
        szh_samples = szh.process_all(force_rebuild=shenzhen_force_rebuild)
        all_samples.extend(szh_samples)
        logger.info(f"Shenzhen: {len(szh_samples)} samples")

    # Tổng kết
    logger.info(f"\nTổng cộng: {len(all_samples)} samples")
    label_counts = {}
    for _, lb in all_samples:
        label_counts[lb] = label_counts.get(lb, 0) + 1
    for lb, count in sorted(label_counts.items()):
        logger.info(f"  {lb}: {count}")

    return all_samples
