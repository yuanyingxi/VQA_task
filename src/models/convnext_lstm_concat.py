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
import torchvision.models as models
from torchvision.models.convnext import ConvNeXt_Base_Weights

from src.configs.convnext_lstm_concat_config import (
    IMG_FEAT_DIM, EMBED_DIM, LSTM_HIDDEN,
    FUSION_DIM, MLP_HIDDEN, DROPOUT, FREEZE_BACKBONE, FREEZE_ENCODER_LAYERS,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Image Encoder
# ---------------------------------------------------------------------------

class ConvNeXtEncoder(nn.Module):
    """
    ConvNeXt-B feature extractor: returns avgpool features (1024-d).
    """

    def __init__(
            self,
            freeze_backbone: bool = FREEZE_BACKBONE,
            freeze_encoder_layers: int = FREEZE_ENCODER_LAYERS,
        ) -> None:
        super().__init__()

        # Load ImageNet-pretrained ConvNeXt-B
        convnext = models.convnext_base(weights=ConvNeXt_Base_Weights.IMAGENET1K_V1)
        logger.info("ConvNeXt-B loaded with ImageNet pretrained weights (IMAGENET1K_V1).")

        # Keep features + avgpool, discard the classification head
        self.features = convnext.features
        self.avgpool = convnext.avgpool

        # Freeze backbone parameters
        if freeze_backbone:
            idx = {
                0: 1,    # stem only
                1: 3,    # + stage0 + down0
                2: 5,    # + stage1 + down1
                3: 7,    # + stage2 + down2
                4: 8,    # everything (features[:8] = all features)
            }.get(freeze_encoder_layers, 0)

            for i in range(idx):
                for param in self.features[i].parameters():
                    param.requires_grad = False

            # Count frozen vs trainable
            n_frozen = sum(p.numel() for p in self.features.parameters()
                           if not p.requires_grad) / 1e6
            n_train = sum(p.numel() for p in self.features.parameters()
                          if p.requires_grad) / 1e6
            logger.info(
                "ConvNeXt-B partially frozen (%.1fM frozen, %.1fM trainable "
                "— stage %d+ trainable).",
                n_frozen, n_train,
                freeze_encoder_layers,
            )
        else:
            logger.info("ConvNeXt-B backbone is fully trainable.")

        self.output_dim = IMG_FEAT_DIM  # 1024

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Extract 1024-d pooled features.

        Args:
            images: (B, 3, 224, 224) float tensor, ImageNet-normalized.

        Returns:
            features: (B, 1024) float tensor.
        """
        x = self.features(images)   # (B, 1024, 7, 7)
        x = self.avgpool(x)         # (B, 1024, 1, 1)
        x = x.flatten(1)            # (B, 1024)
        return x


# ---------------------------------------------------------------------------
# Text Encoder
# ---------------------------------------------------------------------------

class LSTMEncoder(nn.Module):
    """
    LSTM question encoder: returns last hidden state (1024-d).
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = EMBED_DIM,
        hidden_dim: int = LSTM_HIDDEN,
        padding_idx: int = 0,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.hidden_dim = hidden_dim

    def forward(
        self,
        question_indices: torch.Tensor,
        question_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """
        Encode question into a 1024-d vector.

        Args:
            question_indices:  (B, L) long tensor, padded indices.
            question_lengths:  (B,)  int tensor, original lengths.

        Returns:
            last_hidden: (B, 1024) float tensor, last layer's final hidden state.
        """
        emb = self.embedding(question_indices)  # (B, L, embed_dim)

        packed = nn.utils.rnn.pack_padded_sequence(
            emb, question_lengths.cpu(), batch_first=True, enforce_sorted=False,
        )
        _, (h_n, _) = self.lstm(packed)  # h_n: (1, B, hidden_dim)
        last_hidden = h_n[-1]            # (B, hidden_dim)
        return last_hidden


# ---------------------------------------------------------------------------
# Full Model
# ---------------------------------------------------------------------------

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
        """
        Initialize fusion MLP layers with xavier uniform.
        """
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
        """
        Forward pass.

        Args:
            images:            (B, 3, 224, 224)
            question_indices:  (B, L) padded token ids
            question_lengths:  (B,)  original lengths

        Returns:
            logits: (B, num_answers) classification logits.
        """
        img_feat = self.image_encoder(images)                          # (B, 1024)
        qst_feat = self.text_encoder(question_indices, question_lengths)  # (B, 1024)
        fusion_in = torch.cat([img_feat, qst_feat], dim=1)             # (B, 2048)
        logits = self.fusion(fusion_in)
        return logits
