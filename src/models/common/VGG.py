import logging
import os

import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models.vgg import VGG16_Weights

logger = logging.getLogger(__name__)


def _vgg16_weights_available() -> bool:
    """Check if VGG16 ImageNet weights are already cached on disk."""
    hub_dir = os.path.expanduser(os.path.join("~", ".cache", "torch", "hub", "checkpoints"))
    if not os.path.isdir(hub_dir):
        return False
    for fname in os.listdir(hub_dir):
        if fname.startswith("vgg16-") and fname.endswith(".pth") and "partial" not in fname:
            return True
    return False


class VGG16Encoder(nn.Module):
    """
    VGG16 feature extractor: returns fc7 (4096-d) features.

    Conv layers are frozen by default; only the classifier (fc6/fc7) is trained.

    Args:
        freeze_conv: if True, freeze all conv feature layers.
        feat_dim:    output feature dimension (default 4096, VGG16 fc7).
    """

    def __init__(
        self,
        freeze_conv: bool = True,
        feat_dim: int = 4096,
    ) -> None:
        super().__init__()

        if _vgg16_weights_available():
            vgg = models.vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
        else:
            logger.warning(
                "VGG16 ImageNet weights not found in cache. "
                "Using random initialization (download blocked/slow). "
                "To use pretrained weights, run once with network access: "
                "import torchvision; torchvision.models.vgg16(weights='IMAGENET1K_V1')"
            )
            vgg = models.vgg16(weights=None)

        self.features = vgg.features
        # Classifier up to fc7: Linear → ReLU → Dropout → Linear → ReLU → output 4096
        self.classifier = nn.Sequential(*list(vgg.classifier.children())[:5])

        if freeze_conv:
            for param in self.features.parameters():
                param.requires_grad = False
            n_frozen = sum(p.numel() for p in self.features.parameters()) / 1e6
            n_train = sum(p.numel() for p in self.classifier.parameters()) / 1e6
            logger.info(
                "Image encoder: VGG16 | conv frozen (%.1fM), classifier trainable (%.1fM).",
                n_frozen, n_train,
            )
        else:
            n_total = sum(p.numel() for p in self.parameters()) / 1e6
            logger.info("Image encoder: VGG16 | fully trainable (%.1fM params).", n_total)

        self.output_dim = feat_dim

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Extract 4096-d fc7 features.

        Args:
            images: (B, 3, 224, 224) normalized image tensor.

        Returns:
            features: (B, 4096) float tensor.
        """
        x = self.features(images)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x
