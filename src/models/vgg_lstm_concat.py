"""
VGG16 + LSTM + Concat baseline model for VizWiz-VQA.

Architecture:
  - Image: VGG16 (fc7 features, 4096-d), conv blocks frozen
  - Question: Embedding(300) + LSTM(1024), last hidden state
  - Fusion: Concat(4096+1024=5120) -> Linear(5120, 1024) + ReLU + Dropout -> Linear(1024, num_answers)
"""
import torch
import torch.nn as nn

from src.configs.vgg_lstm_concat_config import (
    IMG_FEAT_DIM, EMBED_DIM, LSTM_HIDDEN,
    FUSION_DIM, MLP_HIDDEN, DROPOUT, FREEZE_CONV,
)
from src.models.common.VGG import VGG16Encoder
from src.models.common.LSTM import LSTMEncoder


class VGG_LSTM_Concat(nn.Module):
    """
    VGG16 + LSTM + Concat baseline for VQA.

    Image features (fc7, 4096) and question features (LSTM last, 1024)
    are concatenated -> MLP -> answer logits.
    """

    def __init__(
        self,
        vocab_size: int,
        num_answers: int,
        freeze_conv: bool = FREEZE_CONV,
        embed_dim: int = EMBED_DIM,
        lstm_hidden: int = LSTM_HIDDEN,
        fusion_dim: int = FUSION_DIM,
        mlp_hidden: int = MLP_HIDDEN,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()

        self.image_encoder = VGG16Encoder(freeze_conv=freeze_conv, feat_dim=IMG_FEAT_DIM)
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
