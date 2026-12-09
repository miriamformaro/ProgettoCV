"""
Dataset PyTorch per Single-Person 2D Pose Estimation (16 keypoint MPII).
Gestisce:
- Conversione 1-based (Matlab) -> 0-based (Python) sui keypoint GT
- Gestione NaN / visibilità (-1 mascherato, 0 e 1 inclusi come in evaluation.ipynb)
- Crop affine 256x192 con aspect ratio 4:3 e padding 1.25x
- Data augmentation: Horizontal Flip (con swap dx/sx MPII), Scale, Rotation, Color Jitter
- Generazione di 16 heatmap gaussiane 64x48
"""
import os
import random
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

# Costanti ufficiali MPII (NON CAMBIARE L'ORDINE)
NUM_KEYPOINTS = 16

JOINT_NAMES = [
    "Right Ankle",    # 0
    "Right Knee",     # 1
    "Right Hip",      # 2
    "Left Hip",       # 3
    "Left Knee",      # 4
    "Left Ankle",     # 5
    "Pelvis",         # 6
    "Thorax",         # 7
    "Upper Neck",     # 8
    "Head Top",       # 9
    "Right Wrist",    # 10
    "Right Elbow",    # 11
    "Right Shoulder", # 12
    "Left Shoulder",  # 13
    "Left Elbow",     # 14
    "Left Wrist",     # 15
]

SKELETON = [
    (0, 1), (1, 2), (2, 6), (6, 3), (3, 4), (4, 5),
    (6, 7), (7, 8), (8, 9),
    (7, 12), (12, 11), (11, 10),
    (7, 13), (13, 14), (14, 15),
]

# Coppie simmetriche destra/sinistra da scambiare durante il flip orizzontale
FLIP_PAIRS = [
    (0, 5),   # Ankle
    (1, 4),   # Knee
    (2, 3),   # Hip
    (10, 15), # Wrist
    (11, 14), # Elbow
    (12, 13), # Shoulder
]

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def bbox_to_center_scale(bbox, aspect_ratio: float = 192.0 / 256.0, pad: float = 1.25):
    """
    Converte una bounding box [x1, y1, x2, y2] in (center, scale_wh)
    mantenendo l'aspect ratio desiderato e aggiungendo un margine (pad).
    """
    x1, y1, x2, y2 = [float(v) for v in bbox]
    w = max(x2 - x1, 1.0)
    h = max(y2 - y1, 1.0)
    center = np.array([x1 + w * 0.5, y1 + h * 0.5], dtype=np.float32)

    if w > aspect_ratio * h:
        h = w / aspect_ratio
    elif w < aspect_ratio * h:
        w = h * aspect_ratio

    scale = np.array([w * pad, h * pad], dtype=np.float32)
    return center, scale


def get_affine_transform(center, scale, rot_deg: float, output_size, inv: bool = False):
    """
    Calcola la matrice affine 2x3 che mappa il crop centrato in `center`
    di dimensione `scale=(w, h)` (ruotato di `rot_deg`) nell'immagine `output_size=(out_w, out_h)`.
    Se `inv=True`, restituisce la trasformazione inversa (output -> immagine originale).
    """
    out_w, out_h = output_size
    src_w, src_h = scale[0], scale[1]

    rot_rad = np.deg2rad(rot_deg)
    sn, cs = np.sin(rot_rad), np.cos(rot_rad)

    # Direzione verso il basso e verso destra nello spazio sorgente
    src_dir_y = np.array([-sn * src_h * 0.5, cs * src_h * 0.5], dtype=np.float32)
    src_dir_x = np.array([cs * src_w * 0.5, sn * src_w * 0.5], dtype=np.float32)

    src_pts = np.zeros((3, 2), dtype=np.float32)
    src_pts[0] = center
    src_pts[1] = center + src_dir_y
    src_pts[2] = center + src_dir_x

    dst_pts = np.zeros((3, 2), dtype=np.float32)
    dst_pts[0] = [out_w * 0.5, out_h * 0.5]
    dst_pts[1] = [out_w * 0.5, out_h]
    dst_pts[2] = [out_w, out_h * 0.5]

    if inv:
        return cv2.getAffineTransform(dst_pts, src_pts)
    return cv2.getAffineTransform(src_pts, dst_pts)


def apply_affine_to_points(pts: np.ndarray, trans: np.ndarray) -> np.ndarray:
    """Applica una matrice affine 2x3 a un array di punti (N, 2)."""
    ones = np.ones((pts.shape[0], 1), dtype=np.float32)
    pts_h = np.concatenate([pts, ones], axis=1)  # (N, 3)
    return (pts_h @ trans.T).astype(np.float32)


def generate_heatmaps(
    keypoints: np.ndarray,
    visibility: np.ndarray,
    input_size=(192, 256),
    hm_size=(48, 64),
    sigma: float = 2.0,
):
    """
    Genera 16 heatmap gaussiane 2D di dimensione (16, hm_h, hm_w) e i pesi (16,).
    - visibility >= 0 (visibile o occluso ma annotato) -> peso 1.0 se dentro la heatmap
    - visibility < 0  (non annotato / NaN)             -> peso 0.0 (escluso dalla loss)
    """
    in_w, in_h = input_size
    hm_w, hm_h = hm_size
    stride_x = in_w / hm_w
    stride_y = in_h / hm_h

    heatmaps = np.zeros((NUM_KEYPOINTS, hm_h, hm_w), dtype=np.float32)
    target_weight = np.zeros((NUM_KEYPOINTS,), dtype=np.float32)

    xs = np.arange(hm_w, dtype=np.float32)[None, :]
    ys = np.arange(hm_h, dtype=np.float32)[:, None]

    for j in range(NUM_KEYPOINTS):
        if visibility[j] < 0 or np.isnan(keypoints[j, 0]) or np.isnan(keypoints[j, 1]):
            continue

        mu_x = keypoints[j, 0] / stride_x
        mu_y = keypoints[j, 1] / stride_y

        # Escludi keypoint finiti fuori dal crop dopo augmentation
        if mu_x < 0 or mu_x >= hm_w or mu_y < 0 or mu_y >= hm_h:
            continue

        heatmaps[j] = np.exp(-((xs - mu_x) ** 2 + (ys - mu_y) ** 2) / (2.0 * sigma ** 2))
        target_weight[j] = 1.0

    return heatmaps, target_weight


class MPIIPoseDataset(Dataset):
    """Dataset PyTorch per il training e la validazione dello Stage 2 (Pose Estimation)."""

    def __init__(
        self,
        df,
        img_dir: str,
        input_size=(192, 256),   # (width, height)
        hm_size=(48, 64),        # (width, height)
        sigma: float = 2.0,
        pad: float = 1.25,
        is_train: bool = True,
        gt_matlab_index: bool = True,
    ):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.input_size = input_size
        self.hm_size = hm_size
        self.sigma = sigma
        self.pad = pad
        self.is_train = is_train
        self.gt_matlab_index = gt_matlab_index

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_name = str(row["image_name"])
        img_path = os.path.join(self.img_dir, img_name)

        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f"Immagine non trovata: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        bbox = np.asarray(row["bbox"], dtype=np.float32)
        keypoints = np.asarray(row["keypoints"], dtype=np.float32).copy()
        visibility = np.asarray(row["visibility"], dtype=np.int64).copy()

        # Conversione Matlab 1-based -> Python 0-based (solo per keypoint annotati)
        valid_mask = (visibility >= 0) & (~np.isnan(keypoints[:, 0])) & (~np.isnan(keypoints[:, 1]))
        if self.gt_matlab_index:
            keypoints[valid_mask] -= 1.0
        # Imputazione sicura per i punti non annotati (fuori range, mascherati dalla loss)
        keypoints[~valid_mask] = -1.0
        visibility[~valid_mask] = -1

        aspect_ratio = self.input_size[0] / self.input_size[1]
        center, scale = bbox_to_center_scale(bbox, aspect_ratio=aspect_ratio, pad=self.pad)
        rot = 0.0

        # Data Augmentation (solo in training)
        if self.is_train:
            # 1. Random Horizontal Flip + swap coppie simmetriche MPII
            if random.random() < 0.5:
                img_w = img.shape[1]
                img = img[:, ::-1, :].copy()
                center[0] = (img_w - 1) - center[0]
                keypoints[valid_mask, 0] = (img_w - 1) - keypoints[valid_mask, 0]
                for left_idx, right_idx in FLIP_PAIRS:
                    keypoints[[left_idx, right_idx]] = keypoints[[right_idx, left_idx]]
                    visibility[[left_idx, right_idx]] = visibility[[right_idx, left_idx]]
                    valid_mask[[left_idx, right_idx]] = valid_mask[[right_idx, left_idx]]

            # 2. Random Scale (±25%) e Rotation (±30°)
            scale = scale * random.uniform(0.75, 1.25)
            if random.random() < 0.6:
                rot = random.uniform(-30.0, 30.0)

        # Crop affine -> input_size (W, H)
        trans = get_affine_transform(center, scale, rot, self.input_size, inv=False)
        crop = cv2.warpAffine(img, trans, self.input_size, flags=cv2.INTER_LINEAR)

        # Trasforma anche i keypoint validi nello spazio del crop
        if valid_mask.any():
            keypoints[valid_mask] = apply_affine_to_points(keypoints[valid_mask], trans)

        # 3. Color Jitter leggero (solo in training)
        if self.is_train and random.random() < 0.5:
            alpha = random.uniform(0.85, 1.15)  # contrasto
            beta = random.uniform(-15.0, 15.0)  # luminosità
            crop = np.clip(crop.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        # Generazione delle 16 heatmap target
        heatmaps, target_weight = generate_heatmaps(
            keypoints, visibility, self.input_size, self.hm_size, self.sigma
        )

        # Normalizzazione ImageNet e formato CHW
        crop_norm = (crop.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        img_tensor = torch.from_numpy(crop_norm.transpose(2, 0, 1))

        meta = {
            "image_name": img_name,
            "center": torch.from_numpy(center),
            "scale": torch.from_numpy(scale),
        }
        return (
            img_tensor,
            torch.from_numpy(heatmaps),
            torch.from_numpy(target_weight),
            meta,
        )
