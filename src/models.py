"""
Modelli per Stage 2 (2D Pose Estimation a 16 keypoint):
1. SimpleBaseline: ResNet-50 + 3 ConvTranspose2d (modello semplice di confronto)
2. HRNetPose:      HRNet-W32 (timm) + leggera fusione multi-scala (modello principale)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


def count_parameters(model: nn.Module) -> int:
    """Restituisce il numero di parametri addestrabili del modello (stile lezioni)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class SimpleBaseline(nn.Module):
    """
    Xiao et al. (ECCV 2018) - Simple Baselines for Human Pose Estimation.
    Backbone ResNet-50 pre-addestrata + 3 layer di Transpose Convolution (deconv).
    Input:  (B, 3, 256, 192) -> Output: (B, 16, 64, 48)
    """

    def __init__(self, num_keypoints: int = 16, pretrained: bool = True):
        super().__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        resnet = models.resnet50(weights=weights)

        # Manteniamo tutti i blocchi convoluzionali fino a layer4 (output stride 32, 2048 canali)
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])

        # 3 blocchi ConvTranspose2d per risalire da stride 32 a stride 4 (x8)
        self.deconv_layers = nn.Sequential(
            self._make_deconv_block(2048, 256),
            self._make_deconv_block(256, 256),
            self._make_deconv_block(256, 256),
        )
        self.final_layer = nn.Conv2d(256, num_keypoints, kernel_size=1)

    @staticmethod
    def _make_deconv_block(in_ch: int, out_ch: int) -> nn.Sequential:
        return nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone(x)
        x = self.deconv_layers(x)
        return self.final_layer(x)


class HRNetPose(nn.Module):
    """
    Pose Estimator basato su HRNet-W32 (da timm) con testa di fusione multi-scala (stride 4 + stride 8).
    Mantiene rappresentazioni ad alta risoluzione per massimizzare PCKh@0.1.
    Input:  (B, 3, 256, 192) -> Output: (B, 16, 64, 48)
    """

    def __init__(
        self,
        backbone_name: str = "hrnet_w32",
        num_keypoints: int = 16,
        pretrained: bool = True,
    ):
        super().__init__()
        import timm

        # Estrae le feature map a stride 4 (index 1) e stride 8 (index 2)
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(1, 2),
        )
        ch_s4, ch_s8 = self.backbone.feature_info.channels()

        self.head = nn.Sequential(
            nn.Conv2d(ch_s4 + ch_s8, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, num_keypoints, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f_s4, f_s8 = self.backbone(x)
        # Upsampling bilineare di f_s8 alla stessa risoluzione di f_s4 (es. 64x48)
        f_s8_up = F.interpolate(f_s8, size=f_s4.shape[-2:], mode="bilinear", align_corners=False)
        fused = torch.cat([f_s4, f_s8_up], dim=1)
        return self.head(fused)


class ViTPosePose(nn.Module):
    """
    ViTPose-Base pre-addestrato su MS COCO Pose (17 keypoint, ~150k pose umane)
    e adattato tassativamente ai 16 keypoint MPII nell'ordine ufficiale 0..15.
    Inizializza i 12 giunti condivisi copiando direttamente i filtri pre-addestrati COCO
    e i 4 giunti centrali (Pelvis, Thorax, Upper Neck, Head Top) dalla media anatomica.
    Input:  (B, 3, 256, 192) -> Output: (B, 16, 64, 48)
    """

    def __init__(
        self,
        model_id: str = "usyd-community/vitpose-base-simple",
        num_keypoints: int = 16,
        pretrained: bool = True,
    ):
        super().__init__()
        from transformers import VitPoseConfig, VitPoseForPoseEstimation

        if pretrained:
            base = VitPoseForPoseEstimation.from_pretrained(model_id)
            old_conv = base.head.conv  # Conv2d(768, 17, kernel_size=3, padding=1)
            new_conv = nn.Conv2d(
                old_conv.in_channels,
                num_keypoints,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
                bias=(old_conv.bias is not None),
            )
            # Mappa anatomica da COCO (17 kp) ai 16 kp MPII (ordine rigido 0..15 invariato)
            coco_to_mpii = {
                0: [16],      # Right Ankle
                1: [14],      # Right Knee
                2: [12],      # Right Hip
                3: [11],      # Left Hip
                4: [13],      # Left Knee
                5: [15],      # Left Ankle
                6: [11, 12],  # Pelvis (media anche)
                7: [5, 6],    # Thorax (media spalle)
                8: [5, 6],    # Upper Neck (warm-start da spalle)
                9: [1, 2],    # Head Top (warm-start da occhi)
                10: [10],     # Right Wrist
                11: [8],      # Right Elbow
                12: [6],      # Right Shoulder
                13: [5],      # Left Shoulder
                14: [7],      # Left Elbow
                15: [9],      # Left Wrist
            }
            if num_keypoints == 16 and old_conv.out_channels == 17:
                with torch.no_grad():
                    for mpii_idx, coco_indices in coco_to_mpii.items():
                        new_conv.weight[mpii_idx] = old_conv.weight[coco_indices].mean(dim=0)
                        if old_conv.bias is not None:
                            new_conv.bias[mpii_idx] = old_conv.bias[coco_indices].mean(dim=0)
            base.head.conv = new_conv
            base.config.num_labels = num_keypoints
            self.vitpose = base
        else:
            cfg = VitPoseConfig.from_pretrained(model_id)
            cfg.num_labels = num_keypoints
            self.vitpose = VitPoseForPoseEstimation(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.vitpose(pixel_values=x).heatmaps
