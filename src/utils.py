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
    Se subpixel=True applica DARK (sviluppo di Taylor al 2° ordine su log-Gaussiana, CVPR 2020).
    heatmaps: shape (B, 16, H, W)
    Ritorna:  coords shape (B, 16, 2)
    """
    B, J, H, W = heatmaps.shape
    if not subpixel:
        flat = heatmaps.reshape(B, J, -1)
        idx = np.argmax(flat, axis=2)
        xs = (idx % W).astype(np.float32)
        ys = (idx // W).astype(np.float32)
        return np.stack([xs, ys], axis=-1)

    xs = np.zeros((B, J), dtype=np.float32)
    ys = np.zeros((B, J), dtype=np.float32)

    for b in range(B):
        for j in range(J):
            hm = heatmaps[b, j]
            max_val = float(np.max(hm))
            if max_val > 0.0:
                hm_smooth = cv2.GaussianBlur(hm, (11, 11), 2.0)
                s_max = float(np.max(hm_smooth))
                if s_max > 1e-6:
                    hm = hm_smooth * (max_val / s_max)

            idx = int(np.argmax(hm))
            px = idx % W
            py = idx // W
            xs[b, j] = float(px)
            ys[b, j] = float(py)

            if 1 <= px < W - 1 and 1 <= py < H - 1:
                patch = np.log(np.maximum(hm[py - 1 : py + 2, px - 1 : px + 2], 1e-6))
                dx = 0.5 * (patch[1, 2] - patch[1, 0])
                dy = 0.5 * (patch[2, 1] - patch[0, 1])
                dxx = patch[1, 2] - 2.0 * patch[1, 1] + patch[1, 0]
                dyy = patch[2, 1] - 2.0 * patch[1, 1] + patch[0, 1]
                dxy = 0.25 * (patch[2, 2] - patch[2, 0] - patch[0, 2] + patch[0, 0])

                det = dxx * dyy - dxy * dxy
                if dxx < -1e-4 and dyy < -1e-4 and det > 1e-6:
                    off_x = -(dyy * dx - dxy * dy) / det
                    off_y = -(-dxy * dx + dxx * dy) / det
                    xs[b, j] += float(np.clip(off_x, -0.75, 0.75))
                    ys[b, j] += float(np.clip(off_y, -0.75, 0.75))
                else:
                    xs[b, j] += 0.25 * float(np.sign(dx))
                    ys[b, j] += 0.25 * float(np.sign(dy))

    return np.stack([xs, ys], axis=-1)


@torch.no_grad()
def predict_heatmaps_tta(model: torch.nn.Module, imgs: torch.Tensor, use_flip: bool = True) -> np.ndarray:
    """Predice le heatmap con Test-Time Augmentation (Horizontal Flip riallineata) e mixed precision."""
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

            # Correzione esatta dello sfasamento sub-pixel (+0.75 px per stride=4) dovuto al flip su griglia
            stride_x = imgs.shape[3] / float(hm.shape[3])
            shift_hm = (stride_x - 1.0) / stride_x
            B, _, H, W = hm_flip_aligned.shape
            gy, gx = torch.meshgrid(
                torch.linspace(-1.0, 1.0, H, device=hm.device, dtype=torch.float32),
                torch.linspace(-1.0, 1.0, W, device=hm.device, dtype=torch.float32) - shift_hm * (2.0 / max(W - 1, 1)),
                indexing="ij",
            )
            grid = torch.stack([gx, gy], dim=-1).unsqueeze(0).expand(B, -1, -1, -1)
            hm_flip_aligned = torch.nn.functional.grid_sample(
                hm_flip_aligned.float(), grid, mode="bilinear", padding_mode="border", align_corners=True
            )
            hm = 0.5 * (hm.float() + hm_flip_aligned)

    return hm.float().cpu().numpy()


def heatmaps_to_original_coords(
    heatmaps: np.ndarray,
    centers: np.ndarray,
    scales: np.ndarray,
    input_size=(192, 256),
    subpixel: bool = True,
    return_conf: bool = False,
):
    """
    Decodifica un batch di heatmap (B, 16, hm_h, hm_w) e proietta i keypoint
    nello spazio dell'immagine originale (coordinate 0-based).
    Se return_conf=True, restituisce anche la confidenza di picco (B, 16) di ciascun giunto.
    """
    B, _, hm_h, hm_w = heatmaps.shape
    in_w, in_h = input_size
    coords_hm = decode_heatmaps(heatmaps, subpixel=subpixel)  # (B, 16, 2)
    kpt_conf = np.max(heatmaps, axis=(2, 3)).astype(np.float32)  # (B, 16)

    # Scala dallo spazio heatmap allo spazio crop (input_size)
    coords_crop = coords_hm.copy()
    coords_crop[:, :, 0] *= (in_w / hm_w)
    coords_crop[:, :, 1] *= (in_h / hm_h)

    coords_orig = np.zeros_like(coords_crop)
    for b in range(B):
        inv_trans = get_affine_transform(centers[b], scales[b], 0.0, input_size, inv=True)
        coords_orig[b] = apply_affine_to_points(coords_crop[b], inv_trans)

    if return_conf:
        return coords_orig, kpt_conf
    return coords_orig


def pose_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    keypoints: np.ndarray,
    iou_thresh: float = 0.55,
    kpt_dist_ratio: float = 0.06,
) -> list:
    """
    Pose-aware Non-Maximum Suppression:
    Elimina i box duplicati attorno alla STESSA persona, ma conserva persone DISTINTE
    anche quando i loro bounding box si sovrappongono fortemente (es. due persone di profilo).
    Ritorna la lista degli indici da mantenere ordinati per score decrescente.
    """
    if len(boxes) == 0:
        return []

    order = np.argsort(-scores)
    keep = []

    for idx in order:
        box_c = boxes[idx]
        kps_c = keypoints[idx]
        is_duplicate = False

        for kept_idx in keep:
            box_k = boxes[kept_idx]
            kps_k = keypoints[kept_idx]

            x1 = max(float(box_c[0]), float(box_k[0]))
            y1 = max(float(box_c[1]), float(box_k[1]))
            x2 = min(float(box_c[2]), float(box_k[2]))
            y2 = min(float(box_c[3]), float(box_k[3]))
            inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            area_c = max(0.0, float(box_c[2] - box_c[0])) * max(0.0, float(box_c[3] - box_c[1]))
            area_k = max(0.0, float(box_k[2] - box_k[0])) * max(0.0, float(box_k[3] - box_k[1]))
            iou = inter / (area_c + area_k - inter + 1e-6)
            containment = inter / (area_c + 1e-6)
            area_ratio = area_c / (area_k + 1e-6)

            # Caso 1: Frammento corporeo (es. singolo braccio mosso) contenuto dentro una persona già rilevata
            if containment > 0.80 and area_ratio < 0.45 and float(scores[idx]) < 0.55:
                is_duplicate = True
                break

            # Caso 2: Box sovrapposti che predicono lo stesso identico scheletro
            if iou > iou_thresh:
                diag = float(np.hypot(box_k[2] - box_k[0], box_k[3] - box_k[1]))
                mean_kp_dist = float(np.linalg.norm(kps_c - kps_k, axis=1).mean())
                if mean_kp_dist < kpt_dist_ratio * max(diag, 1.0):
                    is_duplicate = True
                    break

        if not is_duplicate:
            keep.append(int(idx))

    return keep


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
