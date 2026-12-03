import logging

import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models.vision_transformer import ViT_B_16_Weights

logger = logging.getLogger(__name__)


class ViTEncoder(nn.Module):
    """
    ViT-B/16 feature extractor: returns [CLS] token (768-d).
    """

    def __init__(
            self,
            freeze_backbone: bool = True,
            freeze_encoder_layers: int = 8,
        ) -> None:
        super().__init__()

        vit = models.vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
        logger.info("ViT-B/16 loaded with ImageNet pretrained weights (IMAGENET1K_V1).")

        self.vit = vit

        if freeze_backbone:
            for param in self.vit.conv_proj.parameters():
                param.requires_grad = False
            self.vit.encoder.pos_embedding.requires_grad_(False)

            for i in range(freeze_encoder_layers):
                for param in self.vit.encoder.layers[i].parameters():
                    param.requires_grad = False

            n_frozen = sum(p.numel() for p in self.vit.parameters()
                           if not p.requires_grad) / 1e6
            n_train = sum(p.numel() for p in self.vit.parameters()
                          if p.requires_grad) / 1e6
            logger.info(
                "ViT backbone partially frozen (%.1fM frozen, %.1fM trainable "
                "— last %d of 12 encoder blocks + class_token + ln).",
                n_frozen, n_train,
                12 - freeze_encoder_layers,
            )
        else:
            logger.info("ViT backbone is fully trainable.")

        self.output_dim = 768

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = self.vit._process_input(images)
        n = x.shape[0]
        x = torch.cat(
            [self.vit.class_token.expand(n, -1, -1), x], dim=1
        )
        x = self.vit.encoder(x)
        return x[:, 0]
