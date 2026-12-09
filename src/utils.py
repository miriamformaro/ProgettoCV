"""
Utility principali:
- Decodifica heatmap -> coordinate 0-based (argmax o sub-pixel quadratico/Taylor)
- Inferenza con Flip TTA (con swap simmetrico MPII)
- Valutazione metriche 100% identica a evaluation.ipynb (+ breakdown per giunto)
- Validatore automatico di matricola.json
- Visualizzazione scheletro MPII
"""
import json
import math
import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torchvision.ops import box_iou

from src.dataset import (
    FLIP_PAIRS,
    JOINT_NAMES,
    NUM_KEYPOINTS,
    SKELETON,
    apply_affine_to_points,
    get_affine_transform,
)


# ---------------------------------------------------------------------------
# 1. Decodifica Heatmap (Argmax vs Sub-Pixel) e Flip TTA
# ---------------------------------------------------------------------------

def decode_heatmaps(heatmaps: np.ndarray, subpixel: bool = True) -> np.ndarray:
    """
    Estrae le coordinate (x, y) nello spazio della heatmap (0-based).
    heatmaps: shape (B, 16, H, W)
    Ritorna:  coords shape (B, 16, 2)
    """
    B, J, H, W = heatmaps.shape
    flat = heatmaps.reshape(B, J, -1)
    idx = np.argmax(flat, axis=2)

    xs = (idx % W).astype(np.float32)
    ys = (idx // W).astype(np.float32)

    if subpixel:
        # Raffinamento sub-pixel (fit quadratico locale sui vicini del picco)
        for b in range(B):
            for j in range(J):
                px = int(xs[b, j])
                py = int(ys[b, j])
                hm = heatmaps[b, j]
                if 1 <= px < W - 1:
                    diff_x = hm[py, px + 1] - hm[py, px - 1]
                    xs[b, j] += 0.25 * np.sign(diff_x)
                if 1 <= py < H - 1:
                    diff_y = hm[py + 1, px] - hm[py - 1, px]
                    ys[b, j] += 0.25 * np.sign(diff_y)

    return np.stack([xs, ys], axis=-1)


@torch.no_grad()
def predict_heatmaps_tta(model: torch.nn.Module, imgs: torch.Tensor, use_flip: bool = True) -> np.ndarray:
    """Predice le heatmap con eventuale Test-Time Augmentation (Horizontal Flip) e mixed precision su GPU."""
    use_amp = imgs.is_cuda
    with torch.amp.autocast("cuda", enabled=use_amp):
        hm = model(imgs)
        if use_flip:
            imgs_flip = torch.flip(imgs, dims=[3])
            hm_flip = model(imgs_flip)
            hm_flip = torch.flip(hm_flip, dims=[3])

            # Riallinea i canali destra/sinistra dopo l'unflip
            hm_flip_aligned = hm_flip.clone()
            for left_idx, right_idx in FLIP_PAIRS:
                hm_flip_aligned[:, left_idx] = hm_flip[:, right_idx]
                hm_flip_aligned[:, right_idx] = hm_flip[:, left_idx]

            hm = 0.5 * (hm + hm_flip_aligned)

    return hm.float().cpu().numpy()


def heatmaps_to_original_coords(
    heatmaps: np.ndarray,
    centers: np.ndarray,
    scales: np.ndarray,
    input_size=(192, 256),
    subpixel: bool = True,
) -> np.ndarray:
    """
    Decodifica un batch di heatmap (B, 16, hm_h, hm_w) e proietta i keypoint
    nello spazio dell'immagine originale (coordinate 0-based).
    """
    B, _, hm_h, hm_w = heatmaps.shape
    in_w, in_h = input_size
    coords_hm = decode_heatmaps(heatmaps, subpixel=subpixel)  # (B, 16, 2)

    # Scala dallo spazio heatmap allo spazio crop (input_size)
    coords_crop = coords_hm.copy()
    coords_crop[:, :, 0] *= (in_w / hm_w)
    coords_crop[:, :, 1] *= (in_h / hm_h)

    coords_orig = np.zeros_like(coords_crop)
    for b in range(B):
        inv_trans = get_affine_transform(centers[b], scales[b], 0.0, input_size, inv=True)
        coords_orig[b] = apply_affine_to_points(coords_crop[b], inv_trans)

    return coords_orig


# ---------------------------------------------------------------------------
# 2. Valutazione Metriche (identica a evaluation.ipynb + PCKh per giunto)
# ---------------------------------------------------------------------------

def _match_people(gt_boxes: torch.Tensor, pred_boxes: torch.Tensor, iou_threshold: float = 0.5):
    if len(gt_boxes) == 0 or len(pred_boxes) == 0:
        return []
    ious = box_iou(gt_boxes, pred_boxes).cpu().numpy()
    row_ind, col_ind = linear_sum_assignment(-ious)
    return [(i, j) for i, j in zip(row_ind, col_ind) if ious[i, j] >= iou_threshold]


def _compute_head_size(head_bbox, sc_bias: float = 0.6) -> float:
    x1, y1, x2, y2 = head_bbox
    return float(np.linalg.norm([x2 - x1, y2 - y1]) * sc_bias)


def evaluate_predictions(
    gt_dict: dict,
    pred_dict: dict,
    pckh_threshold: float = 0.1,
    iou_threshold: float = 0.5,
    score_threshold: float = 0.5,
    gt_matlab: bool = True,
    pred_matlab: bool = False,
    verbose: bool = True,
) -> dict:
    """
    Calcola Detection Recall@0.5 e (Weighted-Avg) PCKh@0.1 replicando
    esattamente la logica di evaluation.ipynb.
    """
    excluded_joints = [6, 7]  # Pelvis e Thorax esclusi come in evaluation.ipynb
    total_gt = 0
    total_tp = 0
    total_correct = torch.zeros(NUM_KEYPOINTS)
    total_valid = torch.zeros(NUM_KEYPOINTS)

    for img_name, group in gt_dict.items():
        pred = pred_dict.get(img_name, {})
        gt_keys = list(group.keys())
        pred_keys = list(pred.keys())

        scores = torch.tensor([pred[k]["scores"] for k in pred_keys], dtype=torch.float32)
        keep = scores >= score_threshold

        gt_boxes = torch.tensor([group[k]["bbox"] for k in gt_keys], dtype=torch.float32).reshape(-1, 4)
        pred_boxes = torch.tensor([pred[k]["bbox"] for k in pred_keys], dtype=torch.float32).reshape(-1, 4)
        pred_boxes = pred_boxes[keep]
        pred_keys = [k for k, ok in zip(pred_keys, keep.tolist()) if ok]

        matches = _match_people(gt_boxes, pred_boxes, iou_threshold=iou_threshold)
        total_gt += len(gt_keys)
        total_tp += len(matches)
        matched_gt = dict(matches)

        for i, gt_key in enumerate(gt_keys):
            person_gt = group[gt_key]
            visibility = torch.as_tensor(person_gt["visibility"])
            valid = (visibility >= 0).int()

            if i not in matched_gt:
                total_valid += valid
                continue

            j = matched_gt[i]
            person_pred = pred[pred_keys[j]]
            head_size = _compute_head_size(person_gt["head_bbox"])

            kp_gt = torch.as_tensor(person_gt["keypoints"], dtype=torch.float32)
            kp_pred = torch.as_tensor(person_pred["keypoints"], dtype=torch.float32)
            if gt_matlab:
                kp_gt = kp_gt - 1.0
            if pred_matlab:
                kp_pred = kp_pred - 1.0

            dists = torch.linalg.norm(kp_gt[:, :2] - kp_pred[:, :2], dim=1)
            correct = ((dists / head_size) <= pckh_threshold) & (visibility >= 0)

            total_correct += correct.int()
            total_valid += valid

    detection_recall = total_tp / total_gt if total_gt > 0 else 0.0
    pckh_per_joint = total_correct / total_valid.clamp(min=1)

    joint_counts = total_valid.clone()
    joint_counts[excluded_joints] = 0
    joint_ratio = joint_counts / joint_counts.sum().clamp(min=1)
    mean_pckh = torch.sum(pckh_per_joint * joint_ratio).item()

    per_joint_dict = {JOINT_NAMES[i]: float(pckh_per_joint[i].item()) for i in range(NUM_KEYPOINTS)}

    if verbose:
        print(f"Detection Recall@{iou_threshold}: {detection_recall:.4f} ({total_tp}/{total_gt})")
        print(f"(Weighted-Avg) PCKh@{pckh_threshold}: {mean_pckh:.4f}")

    return {
        "detection_recall": detection_recall,
        "pckh_mean": mean_pckh,
        "pckh_per_joint": per_joint_dict,
    }


# ---------------------------------------------------------------------------
# 3. Validatore del file matricola.json
# ---------------------------------------------------------------------------

def validate_submission_json(pred_path: str, gt_path: str) -> bool:
    """Verifica che il file JSON di output rispetti tutti i vincoli di evaluation.ipynb."""
    with open(gt_path, "r", encoding="utf-8") as f:
        gt = json.load(f)
    with open(pred_path, "r", encoding="utf-8") as f:
        pred = json.load(f)

    missing_imgs = set(gt.keys()) - set(pred.keys())
    assert len(missing_imgs) == 0, f"Mancano {len(missing_imgs)} immagini nel JSON!"

    total_preds = 0
    for img_name in gt.keys():
        persons = pred[img_name]
        assert isinstance(persons, dict), f"{img_name}: atteso dict di persone"
        for pid, p in persons.items():
            total_preds += 1
            assert "bbox" in p and len(p["bbox"]) == 4, f"{img_name}[{pid}]: bbox non valida"
            assert "scores" in p and isinstance(p["scores"], (int, float)), f"{img_name}[{pid}]: chiave 'scores' mancante o non float"
            assert "keypoints" in p and len(p["keypoints"]) == NUM_KEYPOINTS, f"{img_name}[{pid}]: attesi 16 keypoints"
            for kp in p["keypoints"]:
                assert len(kp) == 2, f"{img_name}[{pid}]: ogni keypoint deve avere 2 coordinate [x, y]"
                assert not (math.isnan(kp[0]) or math.isnan(kp[1]) or math.isinf(kp[0]) or math.isinf(kp[1])), \
                    f"{img_name}[{pid}]: trovato NaN o Inf nei keypoints!"

    print(f"VALIDAZIONE SUPERATA! {len(gt)} immagini verificate, {total_preds} predizioni valide.")
    return True


# ---------------------------------------------------------------------------
# 4. Visualizzazione Scheletro (per EDA e Analisi Qualitativa)
# ---------------------------------------------------------------------------

def draw_skeleton(
    img_rgb: np.ndarray,
    bbox=None,
    keypoints=None,
    visibility=None,
    score: float = None,
    box_color=(0, 120, 255),
) -> np.ndarray:
    """Disegna bbox e scheletro a 16 giunti (SKELETON ufficiale) su una copia dell'immagine RGB."""
    vis = img_rgb.copy()
    if bbox is not None:
        x1, y1, x2, y2 = [int(round(v)) for v in bbox]
        cv2.rectangle(vis, (x1, y1), (x2, y2), box_color, 2)
        if score is not None:
            cv2.putText(
                vis, f"Score: {score:.2f}", (x1, max(y1 - 6, 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2, cv2.LINE_AA
            )

    if keypoints is not None:
        kps = np.asarray(keypoints, dtype=np.float32)
        for i, j in SKELETON:
            ok_i = (visibility is None or visibility[i] >= 0) and not np.isnan(kps[i]).any()
            ok_j = (visibility is None or visibility[j] >= 0) and not np.isnan(kps[j]).any()
            if ok_i and ok_j:
                pt1 = (int(round(kps[i, 0])), int(round(kps[i, 1])))
                pt2 = (int(round(kps[j, 0])), int(round(kps[j, 1])))
                cv2.line(vis, pt1, pt2, (0, 255, 0), 2, cv2.LINE_AA)

        for idx in range(len(kps)):
            ok = (visibility is None or visibility[idx] >= 0) and not np.isnan(kps[idx]).any()
            if ok:
                pt = (int(round(kps[idx, 0])), int(round(kps[idx, 1])))
                color = (255, 0, 0) if (visibility is None or visibility[idx] == 1) else (255, 165, 0)
                cv2.circle(vis, pt, 3, color, -1, cv2.LINE_AA)

    return vis
