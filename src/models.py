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
