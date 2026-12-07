"""
Dataset preparation, Face Extraction, and Visual Forensic Feature Engineering
for Deepfake Image Detection (FaceForensics++ & DFDC compatible).
"""

import base64
import io
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms


IMAGE_SIZE = 224
IMAGE_CACHE_SIZE = 128

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_image_transforms(train: bool = False) -> transforms.Compose:
    """Return standard PyTorch image preprocessing transforms."""
    if train:
        return transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


_FACE_CASCADE: Optional[cv2.CascadeClassifier] = None


def _get_face_cascade() -> cv2.CascadeClassifier:
    """Load and cache the Haar face cascade safely even under non-ASCII paths on Windows."""
    global _FACE_CASCADE
    if _FACE_CASCADE is not None and not _FACE_CASCADE.empty():
        return _FACE_CASCADE

    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier()

    if cascade_path.is_file():
        xml_content = cascade_path.read_text(encoding="utf-8")
        fs = cv2.FileStorage(xml_content, cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
        try:
            cascade.read(fs.getFirstTopLevelNode())
        finally:
            fs.release()

    if cascade.empty():
        cascade = cv2.CascadeClassifier(str(cascade_path))

    if cascade.empty():
        raise RuntimeError(f"Failed to load Haar cascade classifier from '{cascade_path}'")

    _FACE_CASCADE = cascade
    return _FACE_CASCADE


def detect_and_extract_face(
    rgb_image: np.ndarray,
    margin_ratio: float = 0.22,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """
    Detect the primary face in an RGB image using OpenCV Haar Cascades.
    Returns (cropped_face_rgb, detection_metadata).
    If no face is detected by the cascade, extracts the central portrait region
    and marks face_detected=False in metadata so the user is informed.
    """
    h, w, _ = rgb_image.shape
    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    face_cascade = _get_face_cascade()

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=4,
        minSize=(max(32, int(min(h, w) * 0.12)), max(32, int(min(h, w) * 0.12))),
    )

    if len(faces) > 0:
        # Select the largest detected face by area
        faces_sorted = sorted(faces, key=lambda b: b[2] * b[3], reverse=True)
        x, y, fw, fh = [int(v) for v in faces_sorted[0]]
        pad_x = int(fw * margin_ratio)
        pad_y = int(fh * margin_ratio)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w, x + fw + pad_x)
        y2 = min(h, y + fh + pad_y)
        face_crop = rgb_image[y1:y2, x1:x2]
        return face_crop, {
            "face_detected": True,
            "num_faces": int(len(faces)),
            "bbox": {"x": x, "y": y, "width": fw, "height": fh},
            "expanded_bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
        }

    # Fallback: central region crop when face is profile, occluded, or synthetic non-cascade match
    crop_w = int(w * 0.7)
    crop_h = int(h * 0.7)
    x1 = (w - crop_w) // 2
    y1 = (h - crop_h) // 2
    face_crop = rgb_image[y1 : y1 + crop_h, x1 : x1 + crop_w]
    return face_crop, {
        "face_detected": False,
        "num_faces": 0,
        "bbox": {"x": x1, "y": y1, "width": crop_w, "height": crop_h},
        "expanded_bbox": {"x1": x1, "y1": y1, "x2": x1 + crop_w, "y2": y1 + crop_h},
    }


def compute_ela_map(rgb_image: np.ndarray, quality: int = 90) -> np.ndarray:
    """
    Compute Error Level Analysis (ELA) residual map by re-encoding as JPEG
    and measuring absolute difference across RGB channels.
    """
    pil_img = Image.fromarray(rgb_image)
    buffer = io.BytesIO()
    pil_img.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    recompressed = np.array(Image.open(buffer).convert("RGB"), dtype=np.float32)
    original = rgb_image.astype(np.float32)
    diff = np.abs(original - recompressed)
    return diff


def extract_visual_forensic_features(rgb_face: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Extract an 8-dimensional normalized forensic feature vector capturing:
      0. ela_mean: Mean JPEG Error Level Analysis residual
      1. ela_std: Standard deviation of ELA residual
      2. ela_p95_ratio: 95th percentile to mean ELA ratio (localized tampering spike)
      3. boundary_seam_anomaly: Ratio of gradient/Laplacian energy on blending boundary ring vs inner face
      4. hf_dct_ratio: High-frequency 2D DCT energy ratio (GAN/Autoencoder upsampling signature)
      5. laplacian_sharpness: Normalized Laplacian variance (blurring/oversharpening indicator)
      6. chroma_gradient_mismatch: Cross-channel RGB gradient decorrelation
      7. noise_residual_std: High-pass spatial noise residual inconsistency
    """
    resized = cv2.resize(rgb_face, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    # 1. Error Level Analysis (ELA)
    ela_diff = compute_ela_map(resized, quality=90)
    ela_gray = np.mean(ela_diff, axis=2) / 255.0
    ela_mean = float(np.mean(ela_gray) * 20.0)
    ela_std = float(np.std(ela_gray) * 20.0)
    ela_p95 = float(np.percentile(ela_gray, 95) * 20.0)

    # 2. Boundary Blending Ring Anomaly (FaceForensics++ / FaceSwap mask border check)
    # Inner core: central [56:168, 56:168]; Blending ring: [28:196, 28:196] minus inner core
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    inner_mask = np.zeros_like(gray, dtype=bool)
    inner_mask[56:168, 56:168] = True
    ring_mask = np.zeros_like(gray, dtype=bool)
    ring_mask[24:200, 24:200] = True
    ring_mask[inner_mask] = False

    inner_lap = float(np.mean(lap[inner_mask]) + 1e-6)
    ring_lap = float(np.mean(lap[ring_mask]) + 1e-6)
    boundary_seam_anomaly = float(np.clip(ring_lap / inner_lap, 0.0, 4.0) / 2.0)

    # 3. 2D Discrete Cosine Transform (DCT) High-Frequency Ratio
    dct_coeff = np.abs(cv2.dct(gray))
    total_dct_energy = float(np.sum(dct_coeff[1:, 1:]) + 1e-6)
    hf_mask = np.zeros_like(dct_coeff, dtype=bool)
    hf_mask[IMAGE_SIZE // 2 :, :] = True
    hf_mask[:, IMAGE_SIZE // 2 :] = True
    hf_dct_ratio = float(np.sum(dct_coeff[hf_mask]) / total_dct_energy)

    # 4. Laplacian Sharpness Score
    lap_var = float(np.var(lap))
    laplacian_sharpness = float(np.clip(lap_var * 50.0, 0.0, 3.0))

    # 5. Chromatic Gradient Decorrelation
    r_ch = resized[:, :, 0].astype(np.float32)
    g_ch = resized[:, :, 1].astype(np.float32)
    b_ch = resized[:, :, 2].astype(np.float32)
    grad_r = np.hypot(cv2.Sobel(r_ch, cv2.CV_32F, 1, 0), cv2.Sobel(r_ch, cv2.CV_32F, 0, 1)).flatten()
    grad_g = np.hypot(cv2.Sobel(g_ch, cv2.CV_32F, 1, 0), cv2.Sobel(g_ch, cv2.CV_32F, 0, 1)).flatten()
    grad_b = np.hypot(cv2.Sobel(b_ch, cv2.CV_32F, 1, 0), cv2.Sobel(b_ch, cv2.CV_32F, 0, 1)).flatten()
    corr_rg = float(np.corrcoef(grad_r + 1e-5, grad_g + 1e-5)[0, 1])
    corr_gb = float(np.corrcoef(grad_g + 1e-5, grad_b + 1e-5)[0, 1])
    chroma_gradient_mismatch = float(np.clip(1.0 - 0.5 * (corr_rg + corr_gb), 0.0, 1.0))

    # 6. Spatial High-Pass Noise Residual Discrepancy between inner face and background
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    noise_res = np.abs(gray - blurred)
    inner_noise = float(np.std(noise_res[inner_mask]) + 1e-6)
    outer_noise = float(np.std(noise_res[~inner_mask]) + 1e-6)
    noise_residual_discrepancy = float(np.clip(abs(inner_noise - outer_noise) / outer_noise, 0.0, 3.0))

    feature_vector = np.array(
        [
            ela_mean,
            ela_std,
            ela_p95,
            boundary_seam_anomaly,
            hf_dct_ratio,
            laplacian_sharpness,
            chroma_gradient_mismatch,
            noise_residual_discrepancy,
        ],
        dtype=np.float32,
    )

    named_metrics = {
        "ela_mean": round(ela_mean, 4),
        "ela_std": round(ela_std, 4),
        "ela_p95": round(ela_p95, 4),
        "boundary_seam_anomaly": round(boundary_seam_anomaly, 4),
        "hf_dct_ratio": round(hf_dct_ratio, 4),
        "laplacian_sharpness": round(laplacian_sharpness, 4),
        "chroma_gradient_mismatch": round(chroma_gradient_mismatch, 4),
        "noise_residual_discrepancy": round(noise_residual_discrepancy, 4),
    }

    return feature_vector, named_metrics


def encode_image_base64(rgb_image: np.ndarray, max_dim: int = 256) -> str:
    """Encode an RGB numpy array into a data:image/png;base64 string for frontend display."""
    h, w, _ = rgb_image.shape
    scale = min(1.0, max_dim / max(h, w))
    if scale < 1.0:
        rgb_image = cv2.resize(rgb_image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    pil_img = Image.fromarray(rgb_image)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def generate_ela_heatmap_base64(rgb_face: np.ndarray) -> str:
    """Create a colorized ELA & boundary artifact heatmap overlay encoded as Base64 PNG."""
    resized = cv2.resize(rgb_face, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    ela_diff = compute_ela_map(resized, quality=88)
    ela_mag = np.mean(ela_diff, axis=2)
    norm_map = np.clip(ela_mag * 12.0, 0, 255).astype(np.uint8)
    heatmap_bgr = cv2.applyColorMap(norm_map, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(resized, 0.55, heatmap_rgb, 0.45, 0)
    return encode_image_base64(blended, max_dim=224)


def split_by_identity(
    records: List[Dict[str, object]],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], List[Dict[str, object]]]:
    """
    Split dataset records by source identity (`identity_id`) so no frames or crops
    from the same person or source video appear in both train and validation/test sets.
    """
    rng = np.random.default_rng(seed)
    identities = sorted({str(r["identity_id"]) for r in records})
    rng.shuffle(identities)

    n_total = len(identities)
    n_train = max(1, int(n_total * train_ratio))
    n_val = max(1, int(n_total * val_ratio))

    train_ids = set(identities[:n_train])
    val_ids = set(identities[n_train : n_train + n_val])
    test_ids = set(identities[n_train + n_val :])

    train_split = [r for r in records if str(r["identity_id"]) in train_ids]
    val_split = [r for r in records if str(r["identity_id"]) in val_ids]
    test_split = [r for r in records if str(r["identity_id"]) in test_ids]
    return train_split, val_split, test_split


class DeepfakeImageDataset(Dataset):
    """
    PyTorch Dataset for loading real and manipulated face images from
    FaceForensics++, DFDC, or the local calibration dataset structure:
      root_dir/
        {split}/
          real/*.png|*.jpg
          fake/*.png|*.jpg
    """

    def __init__(self, split_dir: Path, train: bool = False):
        self.split_dir = Path(split_dir)
        self.transform = get_image_transforms(train=train)
        self.samples: List[Tuple[Path, int]] = []
        self._cache: OrderedDict[int, Tuple[Image.Image, torch.Tensor, torch.Tensor]] = OrderedDict()

        for label_name, label_idx in [("real", 0), ("fake", 1)]:
            class_dir = self.split_dir / label_name
            if class_dir.exists():
                for ext in ("*.png", "*.jpg", "*.jpeg"):
                    for img_path in sorted(class_dir.glob(ext)):
                        self.samples.append((img_path, label_idx))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if idx in self._cache:
            self._cache.move_to_end(idx)
        else:
            img_path, label = self.samples[idx]
            with Image.open(img_path) as source_image:
                pil_img = source_image.convert("RGB")
            rgb_np = np.array(pil_img)
            face_crop, _ = detect_and_extract_face(rgb_np)
            forensic_vec, _ = extract_visual_forensic_features(face_crop)
            face_pil = Image.fromarray(face_crop)
            forensic_tensor = torch.from_numpy(forensic_vec).float()
            label_tensor = torch.tensor(float(label), dtype=torch.float32)
            self._cache[idx] = (face_pil, forensic_tensor, label_tensor)
            if len(self._cache) > IMAGE_CACHE_SIZE:
                self._cache.popitem(last=False)

        face_pil, forensic_tensor, label_tensor = self._cache[idx]
        img_tensor = self.transform(face_pil)
        return img_tensor, forensic_tensor, label_tensor
