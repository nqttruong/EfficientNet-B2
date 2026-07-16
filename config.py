"""
config.py — Cấu hình trung tâm cho toàn bộ pipeline
"""

import os

# ──────────────────────────────────────────────
#  ĐƯỜNG DẪN DATA  (chỉnh theo máy bạn)
# ──────────────────────────────────────────────
DATA_ROOT = "/media/truong/01DBB45ECE0C4E00/dl/EfficientNetB2_yte/data"

LIDC_DIR     = os.path.join(DATA_ROOT, "LIDC-IDRI")
NIH_IMG_DIR = "/media/truong/01DBB45ECE0C4E00/dl/EfficientNetB2_yte/data/NIH_ChestXray/images/images"
NIH_CSV      = os.path.join(DATA_ROOT, "NIH_ChestXray/Data_Entry_2017.csv")
SHENZHEN_DIR = "/media/truong/01DBB45ECE0C4E00/dl/EfficientNetB2_yte/data/Shenzhen/data/Shenzhen/ChinaSet_AllFiles/CXR_png"

CACHE_DIR      = os.path.join(DATA_ROOT, "cache")
OUTPUT_DIR     = "./outputs"
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
LOG_DIR        = os.path.join(OUTPUT_DIR, "logs")

os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# ──────────────────────────────────────────────
#  LABEL MAP
# ──────────────────────────────────────────────
LABEL_MAP = {
    "cancer":    0,
    "benign":    1,
    "infection": 2,
    "normal":    3,
}
LABEL_NAMES = {v: k for k, v in LABEL_MAP.items()}
NUM_CLASSES = 4

# ──────────────────────────────────────────────
#  TIỀN XỬ LÝ ẢNH
# ──────────────────────────────────────────────
IMG_SIZE = 224

# HU window cho CT (lung window)
CT_WINDOW_CENTER = -600
CT_WINDOW_WIDTH  = 1500
CT_HU_MIN = CT_WINDOW_CENTER - CT_WINDOW_WIDTH // 2   # -1350
CT_HU_MAX = CT_WINDOW_CENTER + CT_WINDOW_WIDTH // 2   # 750

# ──────────────────────────────────────────────
#  TRAIN / VAL / TEST SPLIT
# ──────────────────────────────────────────────
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15
RANDOM_SEED = 42

# ──────────────────────────────────────────────
#  DATALOADER
# ──────────────────────────────────────────────
BATCH_SIZE   = 8
NUM_WORKERS  = 4
PIN_MEMORY   = True

# ──────────────────────────────────────────────
#  MODEL
# ──────────────────────────────────────────────
# Tên model trong timm (lấy từ GitHub HuggingFace/timm)
MODEL_NAME  = "efficientnet_b4"      # hoặc "resnet18", "densenet121", ...
PRETRAINED  = True                   # tải weight từ timm hub

# ──────────────────────────────────────────────
#  TRAINING
# ──────────────────────────────────────────────
NUM_EPOCHS    = 30
LR            = 1e-4
LR_MIN        = 1e-6
WEIGHT_DECAY  = 1e-4
PATIENCE      = 7                    # early stopping
GRAD_CLIP     = 1.0

# Class weights (cancer ít nên weight cao)
CLASS_WEIGHTS = [3.0, 1.5, 1.8, 1.0]   # [cancer, benign, infection, normal]

# ──────────────────────────────────────────────
#  LIDC — ngưỡng malignancy
# ──────────────────────────────────────────────
LIDC_CANCER_THRESH  = 4   # >= 4 → cancer
LIDC_BENIGN_THRESH  = 2   # <= 2 → benign
# 3 → bỏ qua (ambiguous)

# Số slice context: lấy thêm k slice trên/dưới nodule để tạo pseudo-3D
LIDC_CONTEXT_SLICES = 0   # 0 = chỉ lấy slice chứa nodule, tăng để lấy thêm

# Tỉ lệ hard negative (slice không có nodule) từ LIDC
LIDC_NEG_RATIO = 0.3      # 30% hard negatives lấy từ volume CT

# ──────────────────────────────────────────────
#  NIH Chest X-ray — mapping
# ──────────────────────────────────────────────
NIH_INFECTION_LABELS = {"Pneumonia", "Consolidation"}  # map → infection
NIH_NORMAL_LABELS    = {"No Finding"}                  # map → normal
# Các nhãn NIH khác sẽ bị bỏ qua

# ──────────────────────────────────────────────
#  SHENZHEN — cấu trúc thư mục
# ──────────────────────────────────────────────
# Mỗi ảnh TB trong Shenzhen có "_1" hoặc nằm trong sub-folder "TB"
# Normal có "_0" hoặc sub-folder "Normal"
# Script hỗ trợ cả hai kiểu

# ──────────────────────────────────────────────
#  AUGMENTATION
# ──────────────────────────────────────────────
AUG_ROTATE      = 15    # độ
AUG_BRIGHTNESS  = 0.2
AUG_CONTRAST    = 0.2
AUG_HFLIP_P     = 0.5
AUG_ELASTIC_P   = 0.3   # elastic transform cho X-ray
