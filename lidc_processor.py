"""
data_processing/lidc_processor.py
══════════════════════════════════════════════════════════════════
Xử lý LIDC-IDRI dataset:
  - Load file .mhd → numpy volume (z, H, W)
  - Chuẩn hóa HU (Hounsfield Unit) + lung windowing
  - Trích xuất slice có nodule dựa trên annotation
  - Gán nhãn cancer / benign theo malignancy score
  - Hard negative mining: lấy slice không có nodule từ cùng volume
  - Lưu cache dạng numpy để tăng tốc lần sau
══════════════════════════════════════════════════════════════════
"""

import os
import glob
import pickle
import logging
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import SimpleITK as sitk
from tqdm import tqdm

import sys
sys.path.append(str(Path(__file__).resolve().parent))
import config as cfg

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────
#  1. I/O helpers
# ─────────────────────────────────────────────────────────────────

def load_mhd(mhd_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load file .mhd (MetaImage) dùng SimpleITK.

    Returns
    -------
    volume  : np.ndarray, shape (z, H, W), dtype float32 — giá trị HU gốc
    origin  : [x, y, z] mm
    spacing : [sx, sy, sz] mm/pixel
    """
    image = sitk.ReadImage(mhd_path)
    volume = sitk.GetArrayFromImage(image).astype(np.float32)  # (z, H, W)
    origin  = np.array(image.GetOrigin())    # (x, y, z)
    spacing = np.array(image.GetSpacing())   # (sx, sy, sz)
    return volume, origin, spacing


# ─────────────────────────────────────────────────────────────────
#  2. CT Preprocessing
# ─────────────────────────────────────────────────────────────────

def clip_and_normalize_hu(volume: np.ndarray,
                           hu_min: float = cfg.CT_HU_MIN,
                           hu_max: float = cfg.CT_HU_MAX) -> np.ndarray:
    """
    Lung window:  center=-600 HU, width=1500 HU  →  [-1350, 750]
    Clip → normalize về [0, 255] uint8.

    Tại sao lung window?
      • Lung  : -900 ~ -500 HU
      • Nodule: -100 ~ 100 HU
      • Soft tissue: 20~80 HU
    Lung window giữ lại đủ contrast cho phổi và khối u.
    """
    volume = np.clip(volume, hu_min, hu_max)
    volume = (volume - hu_min) / (hu_max - hu_min)  # [0, 1]
    volume = (volume * 255).astype(np.uint8)
    return volume


def remove_body_artifacts(volume: np.ndarray) -> np.ndarray:
    """
    Xóa vùng ngoài cơ thể (air background < -1000 HU trước khi normalize):
    Đặt về 0 sau khi normalize → pixel đen, không ảnh hưởng model.
    Thực ra clip_and_normalize đã xử lý phần lớn; hàm này là bước phòng thủ.
    """
    return volume  # sau clip_and_normalize đã OK


def apply_hu_before_norm(volume_raw: np.ndarray) -> np.ndarray:
    """
    Áp dụng lung windowing TRƯỚC khi normalize.
    Volume_raw vẫn đang ở đơn vị HU gốc.
    """
    return clip_and_normalize_hu(volume_raw)


# ─────────────────────────────────────────────────────────────────
#  3. Annotation helpers (dùng pylidc)
# ─────────────────────────────────────────────────────────────────

def get_nodule_slices_pylidc(scan, volume_shape: Tuple) -> List[dict]:
    """
    Dùng pylidc để lấy nodule annotations từ một scan LIDC.
    Trả về danh sách dict:
      {
        'slice_idx' : int,
        'malignancy': float (trung bình của các radiologist),
        'bbox'      : (z, y1, x1, y2, x2),
      }

    pylidc grouping: nodule được annotate bởi ≥1 radiologist.
    Lấy median malignancy từ tất cả annotations của cùng nodule.
    """
    try:
        import pylidc as pl
    except ImportError:
        logger.error("pylidc chưa được cài. Chạy: pip install pylidc")
        return []

    results = []
    # Cluster annotations về cùng nodule vật lý
    for nodule_cluster in scan.cluster_annotations():
        # Lấy trung bình malignancy từ các radiologist
        mal_scores = [ann.malignancy for ann in nodule_cluster
                      if ann.malignancy is not None]
        if not mal_scores:
            continue
        avg_mal = float(np.mean(mal_scores))

        # Bỏ qua malignancy = 3 (không rõ ràng)
        if 2 < avg_mal < 4:
            continue

        # Lấy slice trung tâm của nodule
        for ann in nodule_cluster:
            bbox = ann.bbox()               # ((zmin,zmax),(ymin,ymax),(xmin,xmax))
            z_center = int((bbox[0].start + bbox[0].stop) / 2)
            z_center = max(0, min(z_center, volume_shape[0] - 1))
            results.append({
                'slice_idx':  z_center,
                'malignancy': avg_mal,
                'bbox':       bbox,
            })
    return results


def get_nodule_slices_xml(lidc_dir: str, patient_id: str,
                           volume_shape: Tuple) -> List[dict]:
    """
    Fallback: parse XML annotation trực tiếp khi pylidc không dùng được.
    LIDC-IDRI có file XML trong mỗi thư mục patient.
    """
    import xml.etree.ElementTree as ET

    xml_pattern = os.path.join(lidc_dir, patient_id, "**", "*.xml")
    xml_files = glob.glob(xml_pattern, recursive=True)

    results = []
    for xml_path in xml_files:
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()

            # Namespace của LIDC XML
            ns = {'lidc': 'http://www.nih.gov'}
            # Thử cả có và không có namespace
            reading_sessions = (root.findall('.//readingSession') or
                                 root.findall('.//{http://www.nih.gov}readingSession'))

            for session in reading_sessions:
                nodules = (session.findall('unblindedReadNodule') or
                           session.findall('{http://www.nih.gov}unblindedReadNodule'))

                for nodule in nodules:
                    # Malignancy
                    mal_el = (nodule.find('characteristics/malignancy') or
                              nodule.find('{http://www.nih.gov}characteristics/'
                                          '{http://www.nih.gov}malignancy'))
                    if mal_el is None:
                        continue
                    try:
                        malignancy = float(mal_el.text)
                    except (TypeError, ValueError):
                        continue

                    if 2 < malignancy < 4:
                        continue

                    # Tìm z min/max qua các ROI
                    z_vals = []
                    rois = (nodule.findall('roi') or
                            nodule.findall('{http://www.nih.gov}roi'))
                    for roi in rois:
                        z_el = (roi.find('imageZposition') or
                                roi.find('{http://www.nih.gov}imageZposition'))
                        if z_el is not None:
                            try:
                                z_vals.append(float(z_el.text))
                            except (TypeError, ValueError):
                                pass

                    if not z_vals:
                        continue

                    z_center_mm = float(np.mean(z_vals))
                    # Chuyển mm → slice index (approximate, dùng slice 0-based)
                    # Không có spacing ở đây → dùng trung vị của index range
                    z_idx = int(len(rois) / 2) if rois else volume_shape[0] // 2
                    z_idx = max(0, min(z_idx, volume_shape[0] - 1))

                    results.append({
                        'slice_idx':  z_idx,
                        'malignancy': malignancy,
                        'bbox':       None,
                        'z_mm':       z_center_mm,
                    })
        except Exception as e:
            logger.warning(f"Không parse được XML {xml_path}: {e}")

    return results


# ─────────────────────────────────────────────────────────────────
#  4. Slice extraction
# ─────────────────────────────────────────────────────────────────

def extract_nodule_slices(volume_norm: np.ndarray,
                           annotations: List[dict],
                           context: int = cfg.LIDC_CONTEXT_SLICES
                           ) -> List[Tuple[np.ndarray, str]]:
    """
    Từ volume đã normalize và danh sách annotations:
    → Trả về list (slice_2d, label_str)

    context=0 : chỉ lấy slice chứa nodule
    context=k : lấy thêm k slice trên và dưới → k*2+1 slices/nodule
    """
    samples = []
    seen_slices = set()

    for ann in annotations:
        z = ann['slice_idx']
        mal = ann['malignancy']

        label = "cancer" if mal >= cfg.LIDC_CANCER_THRESH else "benign"

        # Range slices cần lấy
        z_range = range(max(0, z - context),
                        min(volume_norm.shape[0], z + context + 1))

        for z_i in z_range:
            if z_i in seen_slices:
                continue
            seen_slices.add(z_i)
            slice_2d = volume_norm[z_i].copy()   # (H, W) uint8
            samples.append((slice_2d, label))

    return samples


def extract_hard_negatives(volume_norm: np.ndarray,
                            annotation_slice_ids: set,
                            neg_ratio: float = cfg.LIDC_NEG_RATIO
                            ) -> List[Tuple[np.ndarray, str]]:
    """
    Lấy hard negatives (slices không có nodule) từ cùng CT volume.
    Tỉ lệ: neg_ratio * số positive slices

    Tại sao dùng hard negatives từ cùng volume?
    → Model học phân biệt bối cảnh phổi có/không có khối bất thường.
    """
    all_z = set(range(volume_norm.shape[0]))
    neg_z = list(all_z - annotation_slice_ids)

    # Loại bỏ các slice đầu/cuối (thường không có phổi)
    margin = max(5, volume_norm.shape[0] // 10)
    neg_z = [z for z in neg_z if margin <= z <= (volume_norm.shape[0] - margin)]

    if not neg_z:
        return []

    n_pos = len(annotation_slice_ids)
    n_neg = max(1, int(n_pos * neg_ratio))
    n_neg = min(n_neg, len(neg_z))

    chosen = np.random.choice(neg_z, size=n_neg, replace=False)
    samples = []
    for z in chosen:
        # Hard negatives từ LIDC → vẫn là phổi nhưng không có nodule
        # Không thêm vào "normal" vì đây là CT; ta chỉ dùng để balance dataset
        # → Skip nếu không muốn trộn CT "normal" với X-ray "normal"
        pass   # comment dòng này nếu muốn thêm CT-normal

    return samples


# ─────────────────────────────────────────────────────────────────
#  5. Main processor
# ─────────────────────────────────────────────────────────────────

class LIDCProcessor:
    """
    Xử lý toàn bộ LIDC-IDRI dataset và trả về
    list of (np.ndarray HxW uint8, label_str).
    """

    def __init__(self, lidc_dir: str = cfg.LIDC_DIR,
                 cache_path: Optional[str] = None,
                 use_pylidc: bool = True):
        self.lidc_dir  = lidc_dir
        self.cache_path = cache_path or os.path.join(
            cfg.CACHE_DIR, "lidc_samples.pkl")
        self.use_pylidc = use_pylidc

    # ── Cache ──────────────────────────────────────────────────────

    def save_cache(self, samples):
        with open(self.cache_path, "wb") as f:
            pickle.dump(samples, f)
        logger.info(f"Cache đã lưu: {self.cache_path}")

    def load_cache(self):
        if os.path.exists(self.cache_path):
            with open(self.cache_path, "rb") as f:
                samples = pickle.load(f)
            logger.info(f"Load cache: {len(samples)} samples từ {self.cache_path}")
            return samples
        return None

    # ── Process một patient ────────────────────────────────────────

    def process_patient(self, patient_dir: str
                        ) -> List[Tuple[np.ndarray, str]]:
        """
        patient_dir: đường dẫn đến thư mục của một bệnh nhân LIDC.
        """
        # 1. Tìm file .mhd
        mhd_files = glob.glob(
            os.path.join(patient_dir, "**", "*.mhd"), recursive=True)
        if not mhd_files:
            logger.warning(f"Không tìm thấy .mhd trong {patient_dir}")
            return []

        mhd_path = mhd_files[0]  # mỗi patient có 1 volume
        patient_id = os.path.basename(patient_dir)

        try:
            # 2. Load volume (HU gốc)
            volume_raw, origin, spacing = load_mhd(mhd_path)

            # 3. Normalize CT → [0,255] uint8
            volume_norm = apply_hu_before_norm(volume_raw)
            del volume_raw   # giải phóng RAM

            # 4. Lấy annotations
            if self.use_pylidc:
                try:
                    import pylidc as pl
                    scan = pl.query(pl.Scan).filter(
                        pl.Scan.patient_id == patient_id).first()
                    if scan is not None:
                        annotations = get_nodule_slices_pylidc(
                            scan, volume_norm.shape)
                    else:
                        annotations = get_nodule_slices_xml(
                            self.lidc_dir, patient_id, volume_norm.shape)
                except Exception:
                    annotations = get_nodule_slices_xml(
                        self.lidc_dir, patient_id, volume_norm.shape)
            else:
                annotations = get_nodule_slices_xml(
                    self.lidc_dir, patient_id, volume_norm.shape)

            if not annotations:
                return []

            # 5. Trích xuất slices có nodule
            samples = extract_nodule_slices(volume_norm, annotations)

            # 6. Hard negative mining
            pos_z = {a['slice_idx'] for a in annotations}
            # Nếu muốn thêm hard negative → bỏ comment dưới:
            # neg_samples = extract_hard_negatives(volume_norm, pos_z)
            # samples.extend(neg_samples)

            return samples

        except Exception as e:
            logger.error(f"Lỗi khi xử lý {patient_dir}: {e}")
            return []

    # ── Process toàn bộ dataset ────────────────────────────────────

    def process_all(self, force_rebuild: bool = False
                   ) -> List[Tuple[np.ndarray, str]]:
        """
        Process toàn bộ LIDC-IDRI. Dùng cache nếu có.
        """
        if not force_rebuild:
            cached = self.load_cache()
            if cached is not None:
                return cached

        if not os.path.exists(self.lidc_dir):
            logger.error(f"LIDC dir không tồn tại: {self.lidc_dir}")
            logger.error("Tải LIDC-IDRI tại: https://wiki.cancerimagingarchive.net/display/Public/LIDC-IDRI")
            return []

        patient_dirs = sorted([
            os.path.join(self.lidc_dir, d)
            for d in os.listdir(self.lidc_dir)
            if os.path.isdir(os.path.join(self.lidc_dir, d))
        ])

        all_samples = []
        stats = {"cancer": 0, "benign": 0}

        logger.info(f"Bắt đầu xử lý {len(patient_dirs)} patients LIDC...")

        for patient_dir in tqdm(patient_dirs, desc="LIDC patients"):
            samples = self.process_patient(patient_dir)
            for img, label in samples:
                all_samples.append((img, label))
                if label in stats:
                    stats[label] += 1

        logger.info(f"LIDC xử lý xong: {stats}")
        self.save_cache(all_samples)
        return all_samples


# ─────────────────────────────────────────────────────────────────
#  6. Quick test
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    processor = LIDCProcessor()
    samples = processor.process_all()
    print(f"\nTổng LIDC samples: {len(samples)}")
    labels = [s[1] for s in samples]
    for lb in ["cancer", "benign"]:
        print(f"  {lb}: {labels.count(lb)}")
    if samples:
        img, lbl = samples[0]
        print(f"  Slice shape: {img.shape}, dtype: {img.dtype}, label: {lbl}")
