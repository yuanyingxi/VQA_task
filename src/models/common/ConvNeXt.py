import logging

import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models.convnext import ConvNeXt_Base_Weights

logger = logging.getLogger(__name__)


class ConvNeXtEncoder(nn.Module):
    """
    ConvNeXt-B feature extractor.

    Args:
        spatial_output: if True, return spatial feature map (B, C, H, W);
                        if False, return pooled features (B, C).
    """

    def __init__(
            self,
            freeze_backbone: bool = True,
            freeze_encoder_layers: int = 4,
            spatial_output: bool = False,
        ) -> None:
        super().__init__()

        convnext = models.convnext_base(weights=ConvNeXt_Base_Weights.IMAGENET1K_V1)
        logger.info("ConvNeXt-B loaded with ImageNet pretrained weights (IMAGENET1K_V1).")

        self.features = convnext.features
        self.avgpool = convnext.avgpool if not spatial_output else None
        self.spatial_output = spatial_output

        if freeze_backbone:
            idx = {
                0: 0,
                1: 2,
                2: 4,
                3: 6,
                4: 8, 
            }.get(freeze_encoder_layers, 0)
            idx = min(idx, len(self.features))

            for i in range(idx):
                for param in self.features[i].parameters():
                    param.requires_grad = False

            n_frozen = sum(p.numel() for p in self.features.parameters()
                           if not p.requires_grad) / 1e6
            n_train = sum(p.numel() for p in self.features.parameters()
                           if p.requires_grad) / 1e6
            logger.info(
                "ConvNeXt-B partially frozen (%.1fM frozen, %.1fM trainable "
                "— stages 1-%d frozen, stage %d trainable).",
                n_frozen, n_train,
                freeze_encoder_layers, freeze_encoder_layers + 1,
            )
        else:
            logger.info("ConvNeXt-B backbone is fully trainable.")

        self.output_dim = 1024

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = self.features(images)
        if self.avgpool is not None:
            x = self.avgpool(x)
            x = x.flatten(1)
        return x
