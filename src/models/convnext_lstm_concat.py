"""
ConvNeXt-Base + LSTM + Concat model for VizWiz-VQA ablation study.

Architecture:
  - Image: ConvNeXt-B (avgpool, 1024-d), features partially frozen
  - Question: Embedding(300) + LSTM(1024), last hidden state
  - Fusion: Concat(1024+1024=2048) -> Linear(2048, 1024) + ReLU + Dropout -> Linear(1024, num_answers)
"""
import logging

import torch
import torch.nn as nn

from src.configs.convnext_lstm_concat_config import (
    EMBED_DIM, LSTM_HIDDEN,
    FUSION_DIM, MLP_HIDDEN, DROPOUT, FREEZE_BACKBONE, FREEZE_ENCODER_LAYERS,
)
from src.models.common.ConvNeXt import ConvNeXtEncoder
from src.models.common.LSTM import LSTMEncoder

logger = logging.getLogger(__name__)


class ConvNeXt_LSTM_Concat(nn.Module):
    """
    ConvNeXt-B + LSTM + Concat for VQA ablation study.

    Image features (avgpool, 1024) and question features (LSTM last, 1024)
    are concatenated and passed through an MLP classifier.
    """

    def __init__(
        self,
        vocab_size: int,
        num_answers: int,
        freeze_backbone: bool = FREEZE_BACKBONE,
        freeze_encoder_layers: int = FREEZE_ENCODER_LAYERS,
        embed_dim: int = EMBED_DIM,
        lstm_hidden: int = LSTM_HIDDEN,
        fusion_dim: int = FUSION_DIM,
        mlp_hidden: int = MLP_HIDDEN,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()

        self.image_encoder = ConvNeXtEncoder(
            freeze_backbone=freeze_backbone,
            freeze_encoder_layers=freeze_encoder_layers
        )
        self.text_encoder = LSTMEncoder(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            hidden_dim=lstm_hidden,
        )

        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, mlp_hidden),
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
        question_indices: torch.Tensor,
        question_lengths: torch.Tensor,
    ) -> torch.Tensor:
        img_feat = self.image_encoder(images)
        qst_feat = self.text_encoder(question_indices, question_lengths)
        fusion_in = torch.cat([img_feat, qst_feat], dim=1)
        logits = self.fusion(fusion_in)
        return logits
