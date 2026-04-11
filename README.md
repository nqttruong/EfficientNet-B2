# 🫁 Lung Image Classifier
**Input**: CT slice (.mhd) hoặc X-ray (.png/.jpg)  
**Output**: `cancer` | `benign` | `infection` | `normal`

---

## 📦 Cài đặt

```bash
pip install -r requirements.txt
```

---

## 📂 Chuẩn bị data

### Cấu trúc thư mục
```
data/
├── LIDC-IDRI/
│   ├── LIDC-IDRI-0001/
│   │   └── *.mhd + *.raw
│   ├── LIDC-IDRI-0002/
│   └── ...
│
├── NIH_ChestXray/
│   ├── images/                  ← 112,120 ảnh .png
│   └── Data_Entry_2017.csv
│
└── Shenzhen/
    ├── TB/                      ← option A: subfolder
    └── Normal/
    # hoặc CHNCXR_XXXX_0.png / CHNCXR_XXXX_1.png  ← option B: suffix

data/cache/   ← tự tạo khi chạy lần đầu
```

### Link tải dataset
| Dataset | Link | Size |
|---------|------|------|
| LIDC-IDRI | https://wiki.cancerimagingarchive.net/display/Public/LIDC-IDRI | ~125 GB |
| NIH ChestX-ray14 | https://nihcc.app.box.com/v/ChestXray-NIHCC | ~45 GB |
| Shenzhen TB | https://openi.nlm.nih.gov/faq#collection | ~300 MB |

### Cấu hình đường dẫn
Sửa `config.py`:
```python
DATA_ROOT    = "/đường/dẫn/đến/data"
LIDC_DIR     = os.path.join(DATA_ROOT, "LIDC-IDRI")
NIH_IMG_DIR  = os.path.join(DATA_ROOT, "NIH_ChestXray/images")
NIH_CSV      = os.path.join(DATA_ROOT, "NIH_ChestXray/Data_Entry_2017.csv")
SHENZHEN_DIR = os.path.join(DATA_ROOT, "Shenzhen")
```

---

## 🚀 Training

```bash
# Full training (mặc định: phase1=5 epochs, phase2=25 epochs)
python train.py

# Chỉ dùng X-ray (không có LIDC)
python train.py --no-lidc

# Resume từ checkpoint
python train.py --resume outputs/checkpoints/epoch_10.pth

# Custom phases
python train.py --phase1 3 --phase2 30
```

---

## 📊 Evaluation

```bash
python evaluate.py
```

Output:
- `outputs/confusion_matrix.png`
- `outputs/roc_curves.png`  
- `outputs/gradcam_*.png` — Grad-CAM visualization

---

## 🔍 Inference

```bash
# Predict 1 ảnh X-ray
python inference.py path/to/chest_xray.png

# Predict từ CT .mhd (slice giữa)
python inference.py path/to/patient.mhd

# Predict CT slice cụ thể
python inference.py path/to/patient.mhd --slice 120

# Predict toàn bộ thư mục
python inference.py path/to/images/

# Dùng checkpoint cụ thể
python inference.py image.png --checkpoint outputs/checkpoints/best.pth
```

---

## 🏗️ Kiến trúc pipeline

```
LIDC-IDRI (.mhd)          NIH ChestXray          Shenzhen TB
      │                         │                       │
  load_mhd()              load CSV +              detect structure
      │                   filter labels                 │
  HU windowing            CLAHE enhance           CLAHE enhance
  [-1350, 750] HU               │                       │
      │                   balance samples                │
  clip + norm               (3x ratio)                   │
  → [0,255] uint8               │                       │
      │                         └───────────────────────┘
  extract slices                            │
  (malignancy → label)              unified samples list
      │                                     │
  cancer / benign                   train / val / test split
                                     (stratified, 70/15/15)
                                           │
                                    DataLoader +
                                    WeightedSampler +
                                    Albumentations augmentation
                                           │
                                   EfficientNet-B2
                                   (pretrained, timm)
                                           │
                                   2-phase fine-tuning:
                                     Phase 1: freeze backbone
                                     Phase 2: full fine-tune
                                           │
                                    4-class output:
                               [cancer, benign, infection, normal]
```

---

## ⚙️ Config quan trọng

| Param | Default | Mô tả |
|-------|---------|-------|
| `MODEL_NAME` | `efficientnet_b2` | Thay bằng `resnet18` để debug nhanh |
| `BATCH_SIZE` | `32` | Giảm nếu OOM |
| `CLASS_WEIGHTS` | `[3.0, 1.5, 1.5, 1.0]` | cancer được ưu tiên |
| `CT_WINDOW_CENTER` | `-600` | Lung window |
| `CT_WINDOW_WIDTH` | `1500` | Lung window |
| `LIDC_CANCER_THRESH` | `4` | Malignancy >= 4 → cancer |
| `NIH_INFECTION_LABELS` | `{Pneumonia, Consolidation}` | Map → infection |

---

## 🔧 TensorBoard

```bash
tensorboard --logdir outputs/logs
```

---

## ⚠️ Lỗi thường gặp

**`ModuleNotFoundError: pylidc`**  
→ `pip install pylidc` — optional, fallback sang XML parser tự động

**CUDA OOM**  
→ Giảm `BATCH_SIZE` trong `config.py`

**Không tìm thấy LIDC patient**  
→ Kiểm tra `LIDC_DIR` có đúng không, mỗi sub-folder là 1 patient

**NIH: không tìm thấy ảnh**  
→ NIH images chia thành nhiều sub-folder `images_001/`, `images_002/`, v.v.  
→ Gộp tất cả vào 1 thư mục `images/` hoặc sửa `NIH_IMG_DIR` trong config

---

## 📈 Kết quả mong đợi

| Class | Precision | Recall | F1 |
|-------|-----------|--------|----|
| cancer | ~0.75 | ~0.70 | ~0.72 |
| benign | ~0.72 | ~0.68 | ~0.70 |
| infection | ~0.82 | ~0.85 | ~0.83 |
| normal | ~0.88 | ~0.90 | ~0.89 |

*(Kết quả thực tế phụ thuộc vào lượng data và số epoch)*


<!-- python train.py --resume outputs/checkpoints/best.pth -->
