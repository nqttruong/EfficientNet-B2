"""
data_processing/nih_processor.py
══════════════════════════════════════════════════════════════════
Xử lý NIH ChestX-ray14 dataset:
  - Đọc Data_Entry_2017.csv
  - Lọc: Pneumonia / Consolidation → infection
          No Finding → normal
  - Load ảnh PNG (1024x1024 grayscale) → numpy uint8
  - Xử lý ảnh: equalize histogram, denoise
  - Hỗ trợ cả NIH ChestXray-14 và CheXpert format

Dataset link:
  https://nihcc.app.box.com/v/ChestXray-NIHCC

Cấu trúc thư mục mong đợi:
  data/NIH_ChestXray/
    ├── images/              ← 112,120 ảnh .png
    └── Data_Entry_2017.csv  ← metadata + labels
══════════════════════════════════════════════════════════════════
"""

import os
import logging
import pickle
from pathlib import Path
from typing import List, Tuple, Optional, Set
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import sys
sys.path.append(str(Path(__file__).resolve().parent))
import config as cfg

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────
#  1. X-ray image preprocessing
# ─────────────────────────────────────────────────────────────────

def load_xray_image(img_path: str) -> Optional[np.ndarray]:
    """
    Load ảnh X-ray → numpy (H, W) uint8.
    NIH images là PNG 8-bit hoặc 16-bit grayscale; chuẩn hóa về 8-bit.
    """
    try:
        img = Image.open(img_path).convert("L")   # Grayscale
        arr = np.array(img, dtype=np.float32)

        # Nếu 16-bit (range ~0-65535) → scale về 8-bit
        if arr.max() > 255:
            arr = arr / 65535.0 * 255.0

        return arr.astype(np.uint8)
    except Exception as e:
        logger.warning(f"Lỗi load ảnh {img_path}: {e}")
        return None


def clahe_enhance(img: np.ndarray) -> np.ndarray:
    """
    CLAHE (Contrast Limited Adaptive Histogram Equalization).
    Tăng contrast cục bộ cho X-ray → giúp model thấy texture tốt hơn.

    Tại sao CLAHE thay vì global histogram eq?
    → CLAHE tránh khuếch đại noise ở vùng đồng nhất (flat region).
    → Phù hợp với X-ray vì contrast tự nhiên rất thấp.
    """
    try:
        import cv2
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(img)
    except ImportError:
        # Fallback: histogram equalization đơn giản
        from PIL import ImageOps
        pil = Image.fromarray(img)
        pil = ImageOps.equalize(pil)
        return np.array(pil)


def normalize_xray(img: np.ndarray,
                   apply_clahe: bool = True) -> np.ndarray:
    """
    Pipeline chuẩn hóa X-ray:
    1. (Optional) CLAHE để tăng contrast
    2. Normalize về [0, 255] uint8

    Ghi chú: NIH images thường đã OK, CLAHE là optional.
    """
    if apply_clahe:
        img = clahe_enhance(img)

    # Normalize về [0,255] (phòng trường hợp ảnh lệch range)
    img = img.astype(np.float32)
    img_min, img_max = img.min(), img.max()
    if img_max > img_min:
        img = (img - img_min) / (img_max - img_min) * 255
    return img.astype(np.uint8)


# ─────────────────────────────────────────────────────────────────
#  2. Label parsing
# ─────────────────────────────────────────────────────────────────

def parse_nih_labels(label_str: str) -> Set[str]:
    """
    NIH CSV: cột 'Finding Labels' là pipe-separated string.
    Ví dụ: "Pneumonia|Infiltration" → {"Pneumonia", "Infiltration"}
    """
    if pd.isna(label_str) or label_str.strip() == "":
        return set()
    return {l.strip() for l in label_str.split("|")}


def map_to_target_label(nih_labels: Set[str]) -> Optional[str]:
    """
    Map NIH labels → label của chúng ta.

    Quy tắc:
      - Nếu có Pneumonia hoặc Consolidation → "infection"
      - Nếu chỉ có "No Finding" (không có bệnh nào khác) → "normal"
      - Các trường hợp khác → None (bỏ qua)

    Lý do không lấy các nhãn NIH khác (Atelectasis, Effusion, v.v.):
    → Không map được vào 4 class của chúng ta mà không gây nhầm.
    """
    infection_set = cfg.NIH_INFECTION_LABELS
    normal_set    = cfg.NIH_NORMAL_LABELS

    # Ưu tiên infection
    if nih_labels & infection_set:
        return "infection"

    # Normal: phải là "No Finding" duy nhất
    if nih_labels == {"No Finding"}:
        return "normal"

    # Còn lại → skip
    return None


# ─────────────────────────────────────────────────────────────────
#  3. CSV loading
# ─────────────────────────────────────────────────────────────────

def load_nih_csv(csv_path: str) -> pd.DataFrame:
    """
    Load và parse Data_Entry_2017.csv.
    Trả về DataFrame đã có cột 'target_label'.
    """
    logger.info(f"Đọc NIH CSV: {csv_path}")
    df = pd.read_csv(csv_path)

    # Kiểm tra cột bắt buộc
    required_cols = {"Image Index", "Finding Labels"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"CSV thiếu cột: {required_cols - set(df.columns)}")

    # Parse labels
    df["nih_labels"] = df["Finding Labels"].apply(parse_nih_labels)
    df["target_label"] = df["nih_labels"].apply(map_to_target_label)

    # Thống kê
    total = len(df)
    usable = df["target_label"].notna().sum()
    for lb in ["infection", "normal"]:
        n = (df["target_label"] == lb).sum()
        logger.info(f"  NIH {lb}: {n:,} ảnh")
    logger.info(f"  NIH bỏ qua (không map được): {total - usable:,} ảnh")

    # Chỉ giữ rows có label
    df = df[df["target_label"].notna()].copy()
    return df


# ─────────────────────────────────────────────────────────────────
#  4. Sampling strategy
# ─────────────────────────────────────────────────────────────────

def balance_nih_samples(df: pd.DataFrame,
                         max_per_class: Optional[int] = None,
                         seed: int = cfg.RANDOM_SEED) -> pd.DataFrame:
    """
    Cân bằng số lượng infection vs normal.

    NIH dataset:
      - No Finding: ~60,000 ảnh
      - Pneumonia:  ~1,400 ảnh

    → Nếu không balance → model bị bias về normal.
    → Strategy: undersample normal xuống max_per_class
                (hoặc 3x số infection nếu max_per_class=None).
    """
    n_infection = (df["target_label"] == "infection").sum()
    n_normal    = (df["target_label"] == "normal").sum()

    if max_per_class is None:
        # Giữ normal tối đa = 3x infection (trade-off accuracy vs balance)
        max_normal = min(n_normal, n_infection * 3)
        max_infection = n_infection
    else:
        max_normal = min(n_normal, max_per_class)
        max_infection = min(n_infection, max_per_class)

    df_inf = df[df["target_label"] == "infection"].sample(
        n=max_infection, random_state=seed)
    df_nor = df[df["target_label"] == "normal"].sample(
        n=max_normal, random_state=seed)

    result = pd.concat([df_inf, df_nor]).sample(
        frac=1, random_state=seed).reset_index(drop=True)

    logger.info(f"  Sau balance — infection: {max_infection}, normal: {max_normal}")
    return result


# ─────────────────────────────────────────────────────────────────
#  5. Main processor
# ─────────────────────────────────────────────────────────────────

class NIHProcessor:
    """
    Xử lý NIH ChestXray14 dataset.
    Trả về list of (np.ndarray HxW uint8, label_str).
    """

    def __init__(self,
                 img_dir:   str = cfg.NIH_IMG_DIR,
                 csv_path:  str = cfg.NIH_CSV,
                 cache_path: Optional[str] = None,
                 max_per_class: Optional[int] = None,
                 apply_clahe: bool = True):
        self.img_dir       = img_dir
        self.csv_path      = csv_path
        self.cache_path    = cache_path or os.path.join(
            cfg.CACHE_DIR, "nih_samples.pkl")
        self.max_per_class = max_per_class
        self.apply_clahe   = apply_clahe

    # ── Cache ──────────────────────────────────────────────────────

    def save_cache(self, samples):
        with open(self.cache_path, "wb") as f:
            pickle.dump(samples, f)
        logger.info(f"NIH cache lưu tại: {self.cache_path}")

    def load_cache(self):
        if os.path.exists(self.cache_path):
            with open(self.cache_path, "rb") as f:
                samples = pickle.load(f)
            logger.info(f"Load NIH cache: {len(samples)} samples")
            return samples
        return None

    # ── Main ───────────────────────────────────────────────────────

    def process_all(self, force_rebuild: bool = False
                   ) -> List[Tuple[np.ndarray, str]]:
        """
        Trả về [(img uint8, label_str), ...].
        """
        if not force_rebuild:
            cached = self.load_cache()
            if cached is not None:
                return cached

        # Kiểm tra tồn tại
        for p, name in [(self.img_dir, "NIH img_dir"),
                        (self.csv_path, "NIH CSV")]:
            if not os.path.exists(p):
                logger.error(f"{name} không tồn tại: {p}")
                logger.error("Tải NIH ChestX-ray14 tại: "
                             "https://nihcc.app.box.com/v/ChestXray-NIHCC")
                return []

        # Load và filter CSV
        df = load_nih_csv(self.csv_path)
        df = balance_nih_samples(df, self.max_per_class)

        # Load ảnh
        samples = []
        errors  = 0

        for _, row in tqdm(df.iterrows(), total=len(df), desc="NIH X-ray"):
            img_name  = row["Image Index"]
            label     = row["target_label"]
            img_path  = os.path.join(self.img_dir, img_name)

            if not os.path.exists(img_path):
                errors += 1
                continue

            img = load_xray_image(img_path)
            if img is None:
                errors += 1
                continue

            img = normalize_xray(img, apply_clahe=self.apply_clahe)
            img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)
            samples.append((img, label))

        logger.info(f"NIH xử lý xong: {len(samples)} samples, {errors} lỗi")
        for lb in ["infection", "normal"]:
            n = sum(1 for _, l in samples if l == lb)
            logger.info(f"  {lb}: {n}")

        self.save_cache(samples)
        return samples


# ─────────────────────────────────────────────────────────────────
#  6. Quick test
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    processor = NIHProcessor(max_per_class=5000)
    samples = processor.process_all()
    print(f"\nNIH samples: {len(samples)}")
    if samples:
        img, lbl = samples[0]
        print(f"  shape={img.shape}, dtype={img.dtype}, label={lbl}")
