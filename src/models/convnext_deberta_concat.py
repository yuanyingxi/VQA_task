"""
ConvNeXt-Base + DeBERTa-v3 + Concat model for VizWiz-VQA.

Architecture:
  - Image: ConvNeXt-B (avgpool, 1024-d), features partially frozen
  - Question: DeBERTa-v3-base ([CLS] token, 768-d), last 2 layers fine-tuned
  - Fusion: Concat(1024+768=1792) -> Linear(1792, 1024) + ReLU + Dropout -> Linear(1024, num_answers)
"""

import logging

import torch
import torch.nn as nn

from src.configs.convnext_deberta_concat_config import (
    FUSION_DIM, MLP_HIDDEN, DROPOUT,
    FREEZE_BACKBONE, FREEZE_ENCODER_LAYERS,
    FREEZE_DEBERTA, FREEZE_DEBERTA_ENCODER_LAYERS,
)
from src.models.common.ConvNeXt import ConvNeXtEncoder
from src.models.common.DeBERTa import DeBERTaEncoder

logger = logging.getLogger(__name__)


class ConvNeXt_DeBERTa_Concat(nn.Module):
    """
    ConvNeXt-B + DeBERTa-v3 + Concat for VizWiz-VQA.

    Image features (avgpool, 1024) and question features (DeBERTa [CLS], 768)
    are concatenated and passed through an MLP classifier.
    """
    def __init__(
        self,
        vocab_size: int = None,
        num_answers: int = None,
        freeze_backbone: bool = FREEZE_BACKBONE,
        freeze_encoder_layers: int = FREEZE_ENCODER_LAYERS,
        freeze_deberta: bool = FREEZE_DEBERTA,
        freeze_deberta_layers: int = FREEZE_DEBERTA_ENCODER_LAYERS,
        mlp_hidden: int = MLP_HIDDEN,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()

        self.image_encoder = ConvNeXtEncoder(
            freeze_backbone=freeze_backbone,
            freeze_encoder_layers=freeze_encoder_layers,
        )
        self.text_encoder = DeBERTaEncoder(
            freeze_deberta=freeze_deberta,
            freeze_deberta_layers=freeze_deberta_layers,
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
