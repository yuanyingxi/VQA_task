"""
ResNet-50 + LSTM + Concat model for VizWiz-VQA ablation study.

Architecture:
  - Image: ResNet-50 (avgpool features, 2048-d), backbone frozen by default
  - Question: Embedding(300) + LSTM(1024), last hidden state
  - Fusion: Concat(2048+1024=3072) -> Linear(3072, 1024) + ReLU + Dropout -> Linear(1024, num_answers)
"""
import logging

import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models.resnet import ResNet50_Weights

from src.configs.res50_lstm_concat_config import (
    IMG_FEAT_DIM, EMBED_DIM, LSTM_HIDDEN,
    FUSION_DIM, MLP_HIDDEN, DROPOUT, FREEZE_BACKBONE, FREEZE_ENCODER_LAYERS,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Image Encoder
# ---------------------------------------------------------------------------

class ResNet50Encoder(nn.Module):
    """
    ResNet-50 feature extractor: returns pooled 2048-d features.
    """

    def __init__(
            self,
            freeze_backbone: bool = FREEZE_BACKBONE,
            freeze_encoder_layers: int = FREEZE_ENCODER_LAYERS,
        ) -> None:
        super().__init__()

        # Load ImageNet-pretrained ResNet-50
        resnet = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        logger.info("ResNet-50 loaded with ImageNet pretrained weights (IMAGENET1K_V2).")

        # (B, 3, 224, 224) -> (B, 2048, 1, 1)
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])

        # Freeze backbone parameters
        if freeze_backbone:
            # Freeze all backbone layers first
            for param in self.backbone.parameters():
                param.requires_grad = False
            # Unfreeze from layer_n
            # layer indices: 4=layer1, 5=layer2, 6=layer3, 7=layer4
            unfreeze_from = len(self.backbone) - FREEZE_ENCODER_LAYERS
            for i in range(unfreeze_from, len(self.backbone)):
                for param in self.backbone[i].parameters():
                    param.requires_grad = True
            n_frozen = sum(p.numel() for p in self.backbone.parameters()
                           if not p.requires_grad) / 1e6
            n_train = sum(p.numel() for p in self.backbone.parameters()
                          if p.requires_grad) / 1e6
            # layer indices: 4=layer1, 5=layer2, 6=layer3, 7=layer4
            layer_names = ["conv1", "bn1", "relu", "maxpool",
                           "layer1", "layer2", "layer3", "layer4"]
            trainable_layers = layer_names[unfreeze_from:]
            logger.info(
                "ResNet-50 backbone partially frozen (%.1fM frozen, "
                "%.1fM trainable in %s, fusion MLP also trainable).",
                n_frozen, n_train, "+".join(trainable_layers),
            )
        else:
            logger.info("ResNet-50 backbone is fully trainable.")

        self.output_dim = IMG_FEAT_DIM  # 2048

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Extract 2048-d pooled features.

        Args:
            images: (B, 3, 224, 224) float tensor, ImageNet-normalized.

        Returns:
            features: (B, 2048) float tensor.
        """
        x = self.backbone(images)   # (B, 2048, 1, 1)
        x = x.flatten(1)            # (B, 2048)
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

class ResNet_LSTM_Concat(nn.Module):
    """
    ResNet-50 + LSTM + Concat for VQA ablation study.

    Image features (avgpool, 2048) and question features (LSTM last, 1024)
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

        self.image_encoder = ResNet50Encoder(
            freeze_backbone=freeze_backbone,
            freeze_encoder_layers=freeze_encoder_layers, 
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
        img_feat = self.image_encoder(images)                          # (B, 2048)
        qst_feat = self.text_encoder(question_indices, question_lengths)  # (B, 1024)
        fusion_in = torch.cat([img_feat, qst_feat], dim=1)             # (B, 3072)
        logits = self.fusion(fusion_in)
        return logits
