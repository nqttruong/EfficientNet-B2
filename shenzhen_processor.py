"""
data_processing/shenzhen_processor.py
══════════════════════════════════════════════════════════════════
Xử lý Shenzhen Hospital X-ray dataset (TB detection):
  - Lấy TB ảnh → label "infection"
  - Lấy Normal ảnh → label "normal"

Dataset: ~662 X-ray (336 TB, 326 Normal)
Download: https://openi.nlm.nih.gov/faq#collection

Cấu trúc thư mục được hỗ trợ:
  Option A — Subfolder style:
    data/Shenzhen/
      ├── TB/         ← ảnh TB
      └── Normal/     ← ảnh Normal

  Option B — Filename suffix style (chuẩn gốc):
    data/Shenzhen/ClinicalReadings/
      CHNCXR_0001_0.png   ← suffix _0 = Normal
      CHNCXR_0002_1.png   ← suffix _1 = TB

  Option C — Flat + clinical text file:
    data/Shenzhen/
      ClinicalReadings/   ← ảnh
      shenzhen_clinical_data.txt
══════════════════════════════════════════════════════════════════
"""

import os
import re
import cv2
import logging
import pickle
from pathlib import Path
from typing import List, Tuple, Optional, Dict

import numpy as np
from PIL import Image
from tqdm import tqdm

import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config as cfg
from nih_processor import normalize_xray, load_xray_image
logger = logging.getLogger(__name__)

# Shenzhen ảnh thường là JPEG hoặc PNG
SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


# ─────────────────────────────────────────────────────────────────
#  1. Auto-detect cấu trúc thư mục
# ─────────────────────────────────────────────────────────────────

def detect_shenzhen_structure(base_dir: str) -> str:
    """
    Tự động phát hiện cấu trúc thư mục:
    Trả về: "subfolder" | "suffix" | "unknown"
    """
    # Option A: subfolder
    tb_dir  = os.path.join(base_dir, "TB")
    nor_dir = os.path.join(base_dir, "Normal")
    if os.path.isdir(tb_dir) and os.path.isdir(nor_dir):
        return "subfolder"

    # Option B/C: tìm file ảnh có suffix _0 / _1
    img_files = []
    for root, _, files in os.walk(base_dir):
        for f in files:
            if Path(f).suffix.lower() in SUPPORTED_EXTS:
                img_files.append(f)
        if img_files:
            break  # chỉ cần level đầu tiên có ảnh

    suffix_pattern = re.compile(r'_([01])\.')
    matched = [f for f in img_files if suffix_pattern.search(f)]
    if matched:
        return "suffix"

    return "unknown"


# ─────────────────────────────────────────────────────────────────
#  2. Load từng cấu trúc
# ─────────────────────────────────────────────────────────────────

def load_from_subfolder(base_dir: str) -> List[Tuple[str, str]]:
    """
    Load từ cấu trúc TB/ và Normal/ subfolder.
    Trả về [(img_path, label_str), ...]
    """
    entries = []
    mapping = {
        "TB":     "infection",
        "Normal": "normal",
    }
    for folder, label in mapping.items():
        folder_path = os.path.join(base_dir, folder)
        if not os.path.isdir(folder_path):
            logger.warning(f"Không tìm thấy folder: {folder_path}")
            continue
        for fname in os.listdir(folder_path):
            if Path(fname).suffix.lower() in SUPPORTED_EXTS:
                entries.append((os.path.join(folder_path, fname), label))
    return entries


def load_from_suffix(base_dir: str) -> List[Tuple[str, str]]:
    """
    Load từ cấu trúc filename suffix:
      *_0.* → Normal
      *_1.* → TB (infection)

    Shenzhen original naming: CHNCXR_XXXX_0.png / CHNCXR_XXXX_1.png
    """
    suffix_pattern = re.compile(r'_([01])\.[a-zA-Z]+$')
    entries = []

    for root, dirs, files in os.walk(base_dir):
        for fname in files:
            if Path(fname).suffix.lower() not in SUPPORTED_EXTS:
                continue
            m = suffix_pattern.search(fname)
            if m is None:
                continue
            flag = m.group(1)
            label = "infection" if flag == "1" else "normal"
            entries.append((os.path.join(root, fname), label))

    return entries


def load_from_clinical_txt(base_dir: str) -> List[Tuple[str, str]]:
    """
    Fallback: tìm file .txt trong thư mục và parse.
    Shenzhen clinical text thường ghi "normal" hoặc "abnormal".
    """
    txt_files = [f for f in os.listdir(base_dir)
                 if f.endswith(".txt")]
    if not txt_files:
        return []

    entries = []
    for txt_file in txt_files:
        txt_path = os.path.join(base_dir, txt_file)
        # Tên ảnh tương ứng
        img_stem = Path(txt_file).stem
        # Tìm ảnh
        img_path = None
        for ext in SUPPORTED_EXTS:
            candidate = os.path.join(base_dir, img_stem + ext)
            if os.path.exists(candidate):
                img_path = candidate
                break
        if img_path is None:
            continue

        with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read().lower()

        if "normal" in content and "abnormal" not in content:
            label = "normal"
        elif "abnormal" in content or "tb" in content or "tuberculosis" in content:
            label = "infection"
        else:
            continue

        entries.append((img_path, label))

    return entries


# ─────────────────────────────────────────────────────────────────
#  3. Shenzhen-specific image preprocessing
# ─────────────────────────────────────────────────────────────────

def preprocess_shenzhen_image(img: np.ndarray) -> np.ndarray:
    """
    Shenzhen X-ray thường tối hơn NIH và có thể có vùng ngoài phổi lớn.
    Pipeline:
      1. CLAHE (tăng contrast)
      2. Normalize [0,255]

    Ngoài ra, Shenzhen ảnh đôi khi bị mirror (flip ngang) so với chuẩn.
    Không flip ở đây vì augmentation sẽ xử lý.
    """
    return normalize_xray(img, apply_clahe=True)


# ─────────────────────────────────────────────────────────────────
#  4. Main processor
# ─────────────────────────────────────────────────────────────────

class ShenzhenProcessor:
    """
    Xử lý Shenzhen Hospital X-ray dataset.
    Trả về list of (np.ndarray HxW uint8, label_str).
    """

    def __init__(self,
                 shenzhen_dir: str = cfg.SHENZHEN_DIR,
                 cache_path: Optional[str] = None):
        self.shenzhen_dir = shenzhen_dir
        self.cache_path   = cache_path or os.path.join(
            cfg.CACHE_DIR, "shenzhen_samples.pkl")

    # ── Cache ──────────────────────────────────────────────────────

    def save_cache(self, samples):
        with open(self.cache_path, "wb") as f:
            pickle.dump(samples, f)
        logger.info(f"Shenzhen cache: {self.cache_path}")

    def load_cache(self):
        if os.path.exists(self.cache_path):
            with open(self.cache_path, "rb") as f:
                samples = pickle.load(f)
            logger.info(f"Load Shenzhen cache: {len(samples)} samples")
            return samples
        return None

    # ── Main ───────────────────────────────────────────────────────

    def process_all(self, force_rebuild: bool = False
                   ) -> List[Tuple[np.ndarray, str]]:
        if not force_rebuild:
            cached = self.load_cache()
            if cached is not None:
                return cached

        if not os.path.exists(self.shenzhen_dir):
            logger.error(f"Shenzhen dir không tồn tại: {self.shenzhen_dir}")
            logger.error("Tải Shenzhen dataset tại: "
                         "https://openi.nlm.nih.gov/faq#collection")
            return []

        # Auto-detect cấu trúc
        structure = detect_shenzhen_structure(self.shenzhen_dir)
        logger.info(f"Shenzhen cấu trúc: {structure}")

        if structure == "subfolder":
            entries = load_from_subfolder(self.shenzhen_dir)
        elif structure == "suffix":
            entries = load_from_suffix(self.shenzhen_dir)
        else:
            logger.warning("Không nhận ra cấu trúc tự động → thử suffix + subfolder")
            entries = (load_from_suffix(self.shenzhen_dir) or
                       load_from_subfolder(self.shenzhen_dir) or
                       load_from_clinical_txt(self.shenzhen_dir))

        if not entries:
            logger.error("Không tìm thấy ảnh Shenzhen!")
            return []

        # Load và preprocess
        samples = []
        errors  = 0

        for img_path, label in tqdm(entries, desc="Shenzhen X-ray"):
            img = load_xray_image(img_path)
            if img is None:
                errors += 1
                continue
            img = preprocess_shenzhen_image(img)
            # Resize về 224x224 trước khi cache → tiết kiệm RAM
            img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)
            samples.append((img, label))

        logger.info(f"Shenzhen xử lý xong: {len(samples)} samples, {errors} lỗi")
        for lb in ["infection", "normal"]:
            n = sum(1 for _, l in samples if l == lb)
            logger.info(f"  {lb}: {n}")

        self.save_cache(samples)
        return samples


# ─────────────────────────────────────────────────────────────────
#  5. Quick test
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    processor = ShenzhenProcessor()
    samples = processor.process_all()
    print(f"Shenzhen samples: {len(samples)}")
    if samples:
        img, lbl = samples[0]
        print(f"  shape={img.shape}, dtype={img.dtype}, label={lbl}")
