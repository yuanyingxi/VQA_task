"""
VGG16 + DistilBERT + Concat model for VizWiz-VQA.

Architecture:
  - Image: VGG16 (fc7, 4096-d), conv frozen
  - Question: DistilBERT-base-uncased ([CLS], 768-d), last 2 layers fine-tuned
  - Fusion: Concat(4096+768=4864) -> Linear(4864, 1024) + ReLU + Dropout -> Linear(1024, num_answers)
"""
import torch
import torch.nn as nn

from src.configs.vgg_distilbert_concat_config import (
    IMG_FEAT_DIM, FUSION_DIM, MLP_HIDDEN, DROPOUT,
    FREEZE_CONV,
    FREEZE_DISTILBERT, FREEZE_DISTILBERT_LAYERS,
)
from src.models.common.VGG import VGG16Encoder
from src.models.common.DistilBERT import DistilBERTEncoder


class VGG_DistilBERT_Concat(nn.Module):
    """
    VGG16 + DistilBERT + Concat for VizWiz-VQA.
    """

    def __init__(
        self,
        vocab_size: int = None,
        num_answers: int = None,
        freeze_conv: bool = FREEZE_CONV,
        freeze_distilbert: bool = FREEZE_DISTILBERT,
        freeze_distilbert_layers: int = FREEZE_DISTILBERT_LAYERS,
        mlp_hidden: int = MLP_HIDDEN,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()

        self.image_encoder = VGG16Encoder(freeze_conv=freeze_conv, feat_dim=IMG_FEAT_DIM)
        self.text_encoder = DistilBERTEncoder(
            freeze_distilbert=freeze_distilbert,
            freeze_distilbert_layers=freeze_distilbert_layers,
        )

        self.fusion = nn.Sequential(
            nn.Linear(FUSION_DIM, mlp_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, num_answers),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.fusion.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)

    def forward(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        img_feat = self.image_encoder(images)
        txt_feat = self.text_encoder(input_ids, attention_mask)
        fusion_in = torch.cat([img_feat, txt_feat], dim=1)
        logits = self.fusion(fusion_in)
        return logits
