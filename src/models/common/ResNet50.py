import logging

import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models.resnet import ResNet50_Weights

logger = logging.getLogger(__name__)


class ResNet50Encoder(nn.Module):
    """
    ResNet-50 feature extractor: returns pooled 2048-d features.
    """

    def __init__(
            self,
            freeze_backbone: bool = True,
            freeze_encoder_layers: int = 4,
        ) -> None:
        super().__init__()

        resnet = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        logger.info("ResNet-50 loaded with ImageNet pretrained weights (IMAGENET1K_V2).")

        self.backbone = nn.Sequential(*list(resnet.children())[:-1])

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
            unfreeze_from = len(self.backbone) - freeze_encoder_layers
            for i in range(unfreeze_from, len(self.backbone)):
                for param in self.backbone[i].parameters():
                    param.requires_grad = True
            n_frozen = sum(p.numel() for p in self.backbone.parameters()
                           if not p.requires_grad) / 1e6
            n_train = sum(p.numel() for p in self.backbone.parameters()
                          if p.requires_grad) / 1e6
            layer_names = ["conv1", "bn1", "relu", "maxpool",
                           "layer1", "layer2", "layer3", "layer4"]
            trainable_layers = layer_names[unfreeze_from:]
            logger.info(
                "ResNet-50 backbone partially frozen (%.1fM frozen, "
                "%.1fM trainable in %s).",
                n_frozen, n_train, "+".join(trainable_layers),
            )
        else:
            logger.info("ResNet-50 backbone is fully trainable.")

        self.output_dim = 2048

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = self.backbone(images)
        x = x.flatten(1)
        return x
