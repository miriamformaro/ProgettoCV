"""
Funzioni di loss per Pose Estimation (confronto Loss Standard vs Loss Custom):
1. MaskedMSELoss  (Standard): MSE sulle heatmap mascherata su visibility >= 0
2. MaskedOHKMLoss (Custom):   Online Hard Keypoint Mining + pesatura MSE sui giunti più difficili
"""
import torch
import torch.nn as nn


class MaskedMSELoss(nn.Module):
    """
    Loss standard: Mean Squared Error sulle heatmap 2D,
    calcolata solo sui keypoint annotati (target_weight == 1, cioè visibility >= 0).
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        pred_hm: torch.Tensor,
        gt_hm: torch.Tensor,
        target_weight: torch.Tensor,
    ) -> torch.Tensor:
        # pred_hm, gt_hm: (B, 16, H, W) | target_weight: (B, 16)
        per_joint_mse = ((pred_hm - gt_hm) ** 2).mean(dim=(2, 3))  # (B, 16)
        weighted = per_joint_mse * target_weight
        return weighted.sum() / target_weight.sum().clamp(min=1.0)


class MaskedOHKMLoss(nn.Module):
    """
    Loss custom: combina MSE globale (peso alpha) e Online Hard Keypoint Mining (peso 1 - alpha).
    OHKM seleziona per ogni persona i `topk` giunti con errore più alto (es. polsi, caviglie
    o articolazioni occluse), concentrando il gradiente sui casi più difficili.
    """

    def __init__(self, topk: int = 8, global_weight: float = 0.5):
        super().__init__()
        self.topk = topk
        self.global_weight = global_weight

    def forward(
        self,
        pred_hm: torch.Tensor,
        gt_hm: torch.Tensor,
        target_weight: torch.Tensor,
    ) -> torch.Tensor:
        # Errore MSE per singolo giunto: (B, 16)
        per_joint_mse = ((pred_hm - gt_hm) ** 2).mean(dim=(2, 3))
        masked_mse = per_joint_mse * target_weight

        # Componente 1: MSE globale su tutti i giunti validi
        global_loss = masked_mse.sum() / target_weight.sum().clamp(min=1.0)

        # Componente 2: OHKM sui top-K giunti con errore più alto per persona
        k = min(self.topk, masked_mse.shape[1])
        topk_vals, topk_idx = torch.topk(masked_mse, k=k, dim=1)
        topk_weights = torch.gather(target_weight, dim=1, index=topk_idx)
        ohkm_loss = topk_vals.sum() / topk_weights.sum().clamp(min=1.0)

        return self.global_weight * global_loss + (1.0 - self.global_weight) * ohkm_loss
