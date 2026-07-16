"""
inference.py
══════════════════════════════════════════════════════════════════
Predict ảnh phổi (CT slice / X-ray) với:
  • GradCAM overlay — bác sĩ thấy model nhìn vào đâu
  • Patient mode   — predict toàn bộ thư mục ảnh 1 bệnh nhân
  • Lung filter    — chỉ giữ slice thực sự có phổi
  • Lưu PNG kết quả trực quan

Dùng:
  # 1 ảnh đơn
  python inference.py image.png

  # Toàn bộ ảnh 1 bệnh nhân
  python inference.py /path/to/patient_folder/ --patient

  # Chỉ định checkpoint
  python inference.py image.png --checkpoint outputs/checkpoints/best.pth
══════════════════════════════════════════════════════════════════
"""

import os
import logging
from pathlib import Path
from typing import Union, List, Tuple, Dict, Optional
from collections import Counter

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

import config as cfg
from model import create_model, load_checkpoint
from dataset import get_val_transform, numpy_to_3channel

logger = logging.getLogger(__name__)

LABEL_COLORS_BGR = {
    "cancer":    (0,   0,   220),
    "benign":    (0,   165, 255),
    "infection": (220, 80,  0  ),
    "normal":    (0,   200, 60 ),
}


# ─────────────────────────────────────────────────────────────────
#  1. Image helpers
# ─────────────────────────────────────────────────────────────────

def load_single_image(img_path: str) -> np.ndarray:
    img = Image.open(img_path).convert("L")
    arr = np.array(img, dtype=np.float32)
    if arr.max() > 255:
        arr = arr / 65535.0 * 255.0
    return arr.astype(np.uint8)


def preprocess_for_inference(img: np.ndarray) -> torch.Tensor:
    img_3ch   = numpy_to_3channel(img)
    transform = get_val_transform()
    tensor    = transform(image=img_3ch)["image"].unsqueeze(0)
    return tensor


# ─────────────────────────────────────────────────────────────────
#  2. Lung slice filter
# ─────────────────────────────────────────────────────────────────

def is_lung_slice(img: np.ndarray,
                  dark_ratio_min: float = 0.20,
                  dark_ratio_max: float = 0.60,
                  dark_thresh: int = 60) -> bool:
    """
    Kiểm tra slice có chứa phổi không.
    Phổi = vùng tối (không khí, HU thấp).
      dark_ratio_min: phải có ít nhất 8% pixel tối
      dark_ratio_max: không quá 70% tối (không phải slice ngoài cơ thể)
    """
    dark_pixels = (img < dark_thresh).sum()
    ratio = dark_pixels / img.size
    return dark_ratio_min < ratio < dark_ratio_max


def filter_lung_slices(img_files: List[str],
                        dark_ratio_min: float = 0.15,
                        dark_ratio_max: float = 0.65) -> List[str]:
    lung_files = []
    for f in img_files:
        try:
            img = load_single_image(f)
            if is_lung_slice(img, dark_ratio_min, dark_ratio_max):
                lung_files.append(f)
        except Exception:
            pass
    return lung_files


# ─────────────────────────────────────────────────────────────────
#  3. GradCAM
# ─────────────────────────────────────────────────────────────────

class GradCAM:
    def __init__(self, model: nn.Module):
        self.model       = model
        self.gradients   = None
        self.activations = None
        self._hook()

    def _hook(self):
        target = None
        for m in self.model.backbone.modules():
            if isinstance(m, nn.Conv2d):
                target = m
        if target is None:
            raise RuntimeError("Không tìm thấy Conv2d layer")
        self.target = target
        target.register_forward_hook(
            lambda m, i, o: setattr(self, 'activations', o.detach()))
        target.register_full_backward_hook(
            lambda m, gi, go: setattr(self, 'gradients', go[0].detach()))

    def generate(self, tensor: torch.Tensor,
                 class_idx: int = None) -> Tuple[np.ndarray, int]:
        self.model.eval()
        tensor = tensor.clone().requires_grad_(True)
        logits = self.model(tensor)
        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()
        self.model.zero_grad()
        logits[0, class_idx].backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam).squeeze().cpu().numpy()
        if cam.max() > 0:
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        return cam, class_idx


# ─────────────────────────────────────────────────────────────────
#  4. Visualization
# ─────────────────────────────────────────────────────────────────

def make_gradcam_overlay(img_gray: np.ndarray,
                          cam: np.ndarray,
                          size: int = 512) -> np.ndarray:
    img_rs  = cv2.resize(img_gray, (size, size))
    cam_rs  = cv2.resize(cam, (size, size))
    heatmap = cv2.applyColorMap(
        (cam_rs * 255).astype(np.uint8), cv2.COLORMAP_JET)
    img_bgr = cv2.cvtColor(img_rs, cv2.COLOR_GRAY2BGR)
    return cv2.addWeighted(img_bgr, 0.5, heatmap, 0.5, 0)


def draw_result_panel(img_gray: np.ndarray,
                       cam: np.ndarray,
                       result: Dict,
                       filename: str = "",
                       size: int = 512) -> np.ndarray:
    """
    Tạo ảnh 3 cột: [Ảnh gốc] | [GradCAM] | [Kết quả]
    """
    # Cột 1: ảnh gốc
    col1 = cv2.cvtColor(cv2.resize(img_gray, (size, size)), cv2.COLOR_GRAY2BGR)

    # Cột 2: GradCAM overlay
    col2 = make_gradcam_overlay(img_gray, cam, size)

    # Cột 3: bảng kết quả
    col3  = np.ones((size, size, 3), dtype=np.uint8) * 30
    label = result["label"]
    conf  = result["confidence"]
    probs = result["probabilities"]
    color = LABEL_COLORS_BGR.get(label, (255, 255, 255))

    cv2.putText(col3, "LUNG AI CLASSIFIER",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200,200,200), 1)
    cv2.putText(col3, os.path.basename(filename)[:28],
                (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150,150,150), 1)
    cv2.putText(col3, label.upper(),
                (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.4, color, 2)
    cv2.putText(col3, f"Confidence: {conf:.1%}",
                (20, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220,220,220), 1)
    cv2.line(col3, (20, 185), (size-20, 185), (80,80,80), 1)

    y = 215
    for cls, p in sorted(probs.items(), key=lambda x: -x[1]):
        c = LABEL_COLORS_BGR.get(cls, (180,180,180))
        cv2.putText(col3, cls, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200,200,200), 1)
        cv2.rectangle(col3, (130, y-14), (size-20, y+4), (60,60,60), -1)
        bar_w = int((size-20-130) * p)
        if bar_w > 0:
            cv2.rectangle(col3, (130, y-14), (130+bar_w, y+4), c, -1)
        cv2.putText(col3, f"{p:.0%}", (size-55, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230,230,230), 1)
        y += 50

    cv2.line(col3, (20, size-80), (size-20, size-80), (80,80,80), 1)
    cv2.putText(col3, "GradCAM: vung model tap trung",
                (20, size-55), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150,150,150), 1)
    cv2.putText(col3, "Do-cam: cao  |  Xanh: thap",
                (20, size-30), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150,150,150), 1)

    border = np.ones((size, 3, 3), dtype=np.uint8) * 80
    panel  = np.hstack([col1, border, col2, border, col3])

    header = np.ones((45, panel.shape[1], 3), dtype=np.uint8) * 20
    cv2.putText(header, "Original",
                (size//2-40, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,200), 1)
    cv2.putText(header, "GradCAM Overlay",
                (size+size//2-70, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,200), 1)
    cv2.putText(header, "Result",
                (size*2+size//2-30, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,200), 1)

    return np.vstack([header, panel])


# ─────────────────────────────────────────────────────────────────
#  5. LungClassifier
# ─────────────────────────────────────────────────────────────────

class LungClassifier:

    def __init__(self, checkpoint_path: str = None, device: str = None):
        if device:
            self.device = torch.device(device)
        else:
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else
                "mps"  if torch.backends.mps.is_available() else "cpu")
        logger.info(f"Device: {self.device}")

        self.model = create_model(pretrained=False).to(self.device)
        if checkpoint_path is None:
            checkpoint_path = os.path.join(cfg.CHECKPOINT_DIR, "best.pth")
        if os.path.exists(checkpoint_path):
            load_checkpoint(self.model, checkpoint_path, device=str(self.device))
        else:
            logger.warning(f"Không tìm thấy checkpoint: {checkpoint_path}")

        self.model.eval()
        self.gradcam = GradCAM(self.model)

    # ── Single image ──────────────────────────────────────────────

    def predict(self, img_input: Union[str, np.ndarray],
                save_dir: str = None) -> Dict:
        if isinstance(img_input, str):
            img_gray = load_single_image(img_input)
            fname    = img_input
        else:
            img_gray = img_input.copy()
            fname    = "input"

        tensor = preprocess_for_inference(img_gray).to(self.device)
        cam, pred_idx = self.gradcam.generate(tensor)

        with torch.no_grad():
            logits   = self.model(tensor)
            probs_np = F.softmax(logits, dim=1)[0].cpu().numpy()

        pred_label = cfg.LABEL_NAMES[pred_idx]
        confidence = float(probs_np[pred_idx])
        prob_dict  = {cfg.LABEL_NAMES[i]: float(probs_np[i])
                      for i in range(cfg.NUM_CLASSES)}
        result = {"label": pred_label, "confidence": confidence,
                  "probabilities": prob_dict, "predicted_idx": pred_idx}

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            stem     = Path(fname).stem if isinstance(img_input, str) else "result"
            out_path = os.path.join(save_dir, f"{stem}_result.png")
            panel    = draw_result_panel(img_gray, cam, result, fname)
            cv2.imwrite(out_path, panel)
            result["saved_png"] = out_path
            logger.info(f"Lưu: {out_path}")

        return result

    # ── Patient mode ──────────────────────────────────────────────

    def predict_patient(self, folder_path: str,
                        save_dir: str = None,
                        filter_lung: bool = True,
                        top_k_gradcam: int = 5) -> Dict:
        exts = {".png", ".jpg", ".jpeg", ".bmp"}
        all_files = sorted([
            os.path.join(folder_path, f)
            for f in os.listdir(folder_path)
            if Path(f).suffix.lower() in exts
        ])

        if not all_files:
            logger.error(f"Không tìm thấy ảnh trong {folder_path}")
            return {}

        print(f"\nTìm thấy {len(all_files)} slices")

        if filter_lung:
            lung_files = filter_lung_slices(
                all_files
            )
            print(f"Slice có phổi: {len(lung_files)}/{len(all_files)}")
            if not lung_files:
                print("Cảnh báo: không lọc được slice phổi, dùng tất cả.")
                lung_files = all_files
        else:
            lung_files = all_files

        print(f"Đang predict {len(lung_files)} slices...")
        labels     = [cfg.LABEL_NAMES[i] for i in range(cfg.NUM_CLASSES)]
        all_probs  = []
        all_preds  = []
        all_imgs   = []
        all_cams   = []

        for img_path in lung_files:
            try:
                img_gray = load_single_image(img_path)
                tensor   = preprocess_for_inference(img_gray).to(self.device)
                cam, pred_idx = self.gradcam.generate(tensor)
                with torch.no_grad():
                    logits   = self.model(tensor)
                    probs_np = F.softmax(logits, dim=1)[0].cpu().numpy()
                all_probs.append(probs_np)
                all_preds.append(cfg.LABEL_NAMES[pred_idx])
                all_imgs.append(img_gray)
                all_cams.append(cam)
            except Exception as e:
                logger.warning(f"Lỗi {img_path}: {e}")

        if not all_probs:
            logger.error("Không predict được!")
            return {}

        avg_probs   = np.mean(all_probs, axis=0)
        final_idx   = int(avg_probs.argmax())
        final_label = cfg.LABEL_NAMES[final_idx]
        final_conf  = float(avg_probs[final_idx])
        vote        = Counter(all_preds).most_common(1)[0]

        cancer_idx   = labels.index("cancer") if "cancer" in labels else 0
        cancer_probs = [p[cancer_idx] for p in all_probs]
        top_indices  = np.argsort(cancer_probs)[::-1][:top_k_gradcam]

        # In kết quả
        print(f"\n{'═'*50}")
        print(f"  KẾT QUẢ BỆNH NHÂN")
        print(f"{'─'*50}")
        print(f"  Tổng slices    : {len(lung_files)}")
        print(f"  Vote đa số     : {vote[0]} ({vote[1]}/{len(lung_files)})")
        print(f"  Kết quả cuối   : {final_label.upper()} ({final_conf:.1%})")
        print(f"{'─'*50}")
        print(f"  Xác suất trung bình:")
        for lb, p in sorted(zip(labels, avg_probs), key=lambda x: -x[1]):
            bar = "█"*int(p*25) + "░"*(25-int(p*25))
            print(f"    {lb:10s} [{bar}] {p:.1%}")
        print(f"{'─'*50}")
        print(f"  Top {top_k_gradcam} slice nghi ngờ nhất (cancer):")
        for rank, idx in enumerate(top_indices):
            print(f"    #{rank+1}: {os.path.basename(lung_files[idx])} "
                  f"— cancer={cancer_probs[idx]:.1%}")
        print(f"{'═'*50}")

        # Lưu ảnh
        if save_dir is None:
            save_dir = os.path.join(cfg.OUTPUT_DIR,
                                    f"patient_{Path(folder_path).name}")
        os.makedirs(save_dir, exist_ok=True)

        avg_result = {"label": final_label, "confidence": final_conf,
                      "probabilities": dict(zip(labels, avg_probs.tolist()))}

        # Summary: slice nguy hiểm nhất
        top_idx      = top_indices[0]
        summary      = draw_result_panel(
            all_imgs[top_idx], all_cams[top_idx], avg_result,
            filename=f"Most suspicious: {os.path.basename(lung_files[top_idx])}")
        summary_path = os.path.join(save_dir, "00_summary.png")
        cv2.imwrite(summary_path, summary)
        print(f"\n  Summary: {summary_path}")

        # Top-k GradCAM
        for rank, idx in enumerate(top_indices):
            r = {"label":         cfg.LABEL_NAMES[all_probs[idx].argmax()],
                 "confidence":    float(all_probs[idx].max()),
                 "probabilities": dict(zip(labels, all_probs[idx].tolist()))}
            panel    = draw_result_panel(all_imgs[idx], all_cams[idx], r,
                                         filename=lung_files[idx])
            out_path = os.path.join(
                save_dir,
                f"{rank+1:02d}_{os.path.basename(lung_files[idx])}_gradcam.png")
            cv2.imwrite(out_path, panel)
            print(f"  GradCAM #{rank+1}: {out_path}")

        return {"final_label": final_label, "confidence": final_conf,
                "vote": vote[0], "n_slices": len(lung_files),
                "avg_probs": dict(zip(labels, avg_probs.tolist())),
                "top_slices": [lung_files[i] for i in top_indices],
                "save_dir": save_dir}


# ─────────────────────────────────────────────────────────────────
#  6. Print + Entry point
# ─────────────────────────────────────────────────────────────────

def print_result(result: Dict) -> None:
    label = result["label"]
    conf  = result["confidence"]
    probs = result["probabilities"]
    color_map = {"cancer":"\033[91m","benign":"\033[93m",
                 "infection":"\033[94m","normal":"\033[92m"}
    reset = "\033[0m"
    color = color_map.get(label, "")
    print("\n" + "═"*45)
    print(f"  KẾT QUẢ DỰ ĐOÁN")
    print("─"*45)
    print(f"  Label:      {color}{label.upper()}{reset}")
    print(f"  Confidence: {conf:.1%}")
    print("─"*45)
    for cls, p in sorted(probs.items(), key=lambda x: -x[1]):
        bar = "█"*int(p*20) + "░"*(20-int(p*20))
        c   = color_map.get(cls, "")
        print(f"    {cls:10s} {c}[{bar}]{reset} {p:.1%}")
    print("═"*45)
    if "saved_png" in result:
        print(f"\n  PNG lưu tại: {result['saved_png']}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Lung Image Classifier")
    parser.add_argument("input", help="File ảnh hoặc thư mục bệnh nhân")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--patient", action="store_true",
                        help="Chế độ patient: predict toàn bộ thư mục")
    parser.add_argument("--no-filter", action="store_true",
                        help="Không lọc lung slice")
    parser.add_argument("--top-k", type=int, default=5,
                        help="Số slice nguy hiểm nhất cần lưu GradCAM")
    parser.add_argument("--save-dir", default=None,
                        help="Thư mục lưu kết quả PNG")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    clf = LungClassifier(checkpoint_path=args.checkpoint)

    if args.patient or os.path.isdir(args.input):
        clf.predict_patient(
            folder_path   = args.input,
            save_dir      = args.save_dir,
            filter_lung   = not args.no_filter,
            top_k_gradcam = args.top_k,
        )
    else:
        save_dir = args.save_dir or cfg.OUTPUT_DIR
        result   = clf.predict(args.input, save_dir=save_dir)
        print_result(result)