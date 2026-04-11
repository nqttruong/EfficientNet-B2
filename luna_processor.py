"""
luna_processor.py
══════════════════════════════════════════════════════════════════
Xử lý LUNA16 dataset:
  - Load file .mhd → numpy volume (z, H, W)
  - Đọc annotations.csv → tọa độ nodule (mm) → chuyển sang voxel
  - Chuẩn hóa HU (lung window)
  - Trích xuất slice chứa nodule → label "cancer" hoặc "benign"
    (LUNA16 chỉ có nodule xác nhận, dùng diameter để phân loại)
  - Hard negative: slice không có nodule → bỏ qua (không thêm vào dataset)

Cấu trúc thư mục LUNA16:
  data_luna/
    ├── annotations.csv       ← tọa độ + diameter nodule
    ├── candidates.csv        ← tất cả candidates (có FP)
    ├── subset0/subset0/      ← .mhd + .raw
    ├── subset1/subset1/
    └── ...

annotations.csv format:
  seriesuid, coordX, coordY, coordZ, diameter_mm
══════════════════════════════════════════════════════════════════
"""

import os
import glob
import pickle
import logging
from pathlib import Path
from typing import List, Tuple, Optional, Dict

import numpy as np
import pandas as pd
import SimpleITK as sitk
import cv2
from tqdm import tqdm

import config as cfg

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────
#  Config LUNA16
# ─────────────────────────────────────────────────────────────────

LUNA_DIR         = "/media/truong/01DBB45ECE0C4E00/dl/data_luna"
LUNA_ANNOTATIONS = os.path.join(LUNA_DIR, "annotations.csv")
LUNA_SUBSETS = [f"subset{i}" for i in range(10)]

# Phân loại nodule theo diameter (mm):
#   diameter >= 10mm → cancer (khả năng cao ác tính)
#   diameter <  10mm → benign
CANCER_DIAMETER_MM = 10.0

# Số context slice (trên + dưới nodule)
CONTEXT_SLICES = 1   # lấy 3 slices: z-1, z, z+1

CACHE_PATH = os.path.join(cfg.CACHE_DIR, "luna_samples.pkl")


# ─────────────────────────────────────────────────────────────────
#  1. Load .mhd
# ─────────────────────────────────────────────────────────────────

def load_mhd(mhd_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load file .mhd → numpy volume (z, H, W) float32 (HU gốc).
    Returns: volume, origin(x,y,z), spacing(sx,sy,sz)
    """
    image   = sitk.ReadImage(mhd_path)
    volume  = sitk.GetArrayFromImage(image).astype(np.float32)  # (z, H, W)
    origin  = np.array(image.GetOrigin())    # mm
    spacing = np.array(image.GetSpacing())   # mm/voxel
    return volume, origin, spacing


# ─────────────────────────────────────────────────────────────────
#  2. CT preprocessing
# ─────────────────────────────────────────────────────────────────

def normalize_hu(volume: np.ndarray,
                 hu_min: float = cfg.CT_HU_MIN,
                 hu_max: float = cfg.CT_HU_MAX) -> np.ndarray:
    """Lung window → clip → normalize về [0,255] uint8."""
    volume = np.clip(volume, hu_min, hu_max)
    volume = (volume - hu_min) / (hu_max - hu_min)
    return (volume * 255).astype(np.uint8)


# ─────────────────────────────────────────────────────────────────
#  3. Tọa độ mm → voxel index
# ─────────────────────────────────────────────────────────────────

def world_to_voxel(coord_mm: np.ndarray,
                   origin:   np.ndarray,
                   spacing:  np.ndarray) -> np.ndarray:
    """
    Chuyển tọa độ thế giới (mm) → voxel index.

    LUNA16 dùng hệ tọa độ (x, y, z) mm.
    SimpleITK trả về origin/spacing theo thứ tự (x, y, z).
    numpy array có thứ tự (z, y, x).

    coord_mm: [x, y, z] mm
    Trả về: [z_idx, y_idx, x_idx] voxel
    """
    voxel_xyz = (coord_mm - origin) / spacing   # [vx, vy, vz]
    voxel_zyx = voxel_xyz[::-1]                  # đổi thành [vz, vy, vx]
    return np.round(voxel_zyx).astype(int)


# ─────────────────────────────────────────────────────────────────
#  4. Build index: seriesuid → đường dẫn .mhd
# ─────────────────────────────────────────────────────────────────

def build_series_index(luna_dir: str,
                       subsets: List[str]) -> Dict[str, str]:
    """
    Quét tất cả subset, trả về dict:
      { seriesuid: "/path/to/file.mhd" }
    """
    index = {}
    for subset in subsets:
        # Hỗ trợ cả subset0/ và subset0/subset0/
        patterns = [
            os.path.join(luna_dir, subset, "*.mhd"),
            os.path.join(luna_dir, subset, subset, "*.mhd"),
        ]
        for pattern in patterns:
            for mhd_path in glob.glob(pattern):
                uid = Path(mhd_path).stem
                index[uid] = mhd_path

    logger.info(f"Tìm thấy {len(index)} CT scans trong LUNA16")
    return index


# ─────────────────────────────────────────────────────────────────
#  5. Phân loại nodule
# ─────────────────────────────────────────────────────────────────

def classify_nodule(diameter_mm: float) -> str:
    """
    LUNA16 không có malignancy score như LIDC.
    Dùng diameter làm proxy:
      >= 10mm → cancer  (nodule lớn, khả năng ác tính cao)
      <  10mm → benign  (nodule nhỏ, thường lành tính)

    Ngưỡng 10mm dựa trên Fleischner Society guidelines:
    nodule >= 10mm cần biopsy/follow-up tích cực.
    """
    return "cancer" if diameter_mm >= CANCER_DIAMETER_MM else "benign"


# ─────────────────────────────────────────────────────────────────
#  6. Extract slices từ 1 scan
# ─────────────────────────────────────────────────────────────────

def process_one_scan(mhd_path: str,
                     nodules: pd.DataFrame,
                     context: int = CONTEXT_SLICES
                     ) -> List[Tuple[np.ndarray, str]]:
    """
    Load 1 CT scan và trích xuất tất cả slice chứa nodule.

    nodules: DataFrame các nodule của scan này
             columns: coordX, coordY, coordZ, diameter_mm
    """
    try:
        volume_raw, origin, spacing = load_mhd(mhd_path)
        volume_norm = normalize_hu(volume_raw)
        del volume_raw

        samples = []
        seen_slices = set()

        for _, row in nodules.iterrows():
            coord_mm  = np.array([row.coordX, row.coordY, row.coordZ])
            voxel_zyx = world_to_voxel(coord_mm, origin, spacing)
            z_center  = voxel_zyx[0]

            label = classify_nodule(row.diameter_mm)

            # Lấy context slices
            z_min = max(0, z_center - context)
            z_max = min(volume_norm.shape[0] - 1, z_center + context)

            for z in range(z_min, z_max + 1):
                if z in seen_slices:
                    continue
                seen_slices.add(z)

                slice_2d = volume_norm[z].copy()
                # Resize về 224x224 ngay khi extract
                slice_2d = cv2.resize(slice_2d, (224, 224),
                                       interpolation=cv2.INTER_AREA)
                samples.append((slice_2d, label))

        return samples

    except Exception as e:
        logger.warning(f"Lỗi khi xử lý {mhd_path}: {e}")
        return []


# ─────────────────────────────────────────────────────────────────
#  7. Main processor
# ─────────────────────────────────────────────────────────────────

class LUNAProcessor:
    """
    Xử lý LUNA16 → list of (np.ndarray 224x224 uint8, label_str).
    label_str: "cancer" hoặc "benign"
    """

    def __init__(self,
                 luna_dir:    str = LUNA_DIR,
                 annotations: str = LUNA_ANNOTATIONS,
                 cache_path:  str = CACHE_PATH):
        self.luna_dir    = luna_dir
        self.annotations = annotations
        self.cache_path  = cache_path

    def save_cache(self, samples):
        os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
        with open(self.cache_path, "wb") as f:
            pickle.dump(samples, f)
        logger.info(f"Cache lưu: {self.cache_path}")

    def load_cache(self):
        if os.path.exists(self.cache_path):
            with open(self.cache_path, "rb") as f:
                samples = pickle.load(f)
            logger.info(f"Load cache: {len(samples)} samples")
            return samples
        return None

    def process_all(self, force_rebuild: bool = False
                   ) -> List[Tuple[np.ndarray, str]]:

        if not force_rebuild:
            cached = self.load_cache()
            if cached is not None:
                return cached

        # Kiểm tra tồn tại
        if not os.path.exists(self.annotations):
            logger.error(f"Không tìm thấy: {self.annotations}")
            return []

        # Load annotations
        df = pd.read_csv(self.annotations)
        logger.info(f"Tổng annotations: {len(df)} nodules "
                    f"từ {df.seriesuid.nunique()} scans")

        # Thống kê trước
        df["label"] = df["diameter_mm"].apply(classify_nodule)
        logger.info(f"  cancer (>=10mm): {(df.label=='cancer').sum()}")
        logger.info(f"  benign (<10mm):  {(df.label=='benign').sum()}")

        # Build index uid → path
        series_index = build_series_index(self.luna_dir, LUNA_SUBSETS)

        # Process từng scan
        all_samples = []
        stats = {"cancer": 0, "benign": 0}
        missing = 0

        uids = df.seriesuid.unique()
        for uid in tqdm(uids, desc="LUNA16 scans"):
            if uid not in series_index:
                missing += 1
                continue

            mhd_path      = series_index[uid]
            nodules_in_scan = df[df.seriesuid == uid]
            samples = process_one_scan(mhd_path, nodules_in_scan)

            for img, label in samples:
                all_samples.append((img, label))
                stats[label] = stats.get(label, 0) + 1

        logger.info(f"\nLUNA16 xong: {len(all_samples)} samples")
        logger.info(f"  cancer: {stats.get('cancer', 0)}")
        logger.info(f"  benign: {stats.get('benign', 0)}")
        if missing:
            logger.warning(f"  Thiếu {missing} scans (không tìm thấy .mhd)")

        self.save_cache(all_samples)
        return all_samples


# ─────────────────────────────────────────────────────────────────
#  8. Quick test
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    processor = LUNAProcessor()
    samples = processor.process_all()
    print(f"\nTổng LUNA16 samples: {len(samples)}")
    for lb in ["cancer", "benign"]:
        n = sum(1 for _, l in samples if l == lb)
        print(f"  {lb}: {n}")
    if samples:
        img, lbl = samples[0]
        print(f"  shape={img.shape}, dtype={img.dtype}, label={lbl}")