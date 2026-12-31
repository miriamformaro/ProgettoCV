import torch
import torch.nn as nn


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class ViTPosePose(nn.Module):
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
            old_conv = base.head.conv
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
