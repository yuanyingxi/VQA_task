"""
ViT-B/16 + BERT + Concat model for VizWiz-VQA.

Architecture:
  - Image: ViT-B/16 ([CLS] token, 768-d), conv_proj + early encoder layers frozen
  - Question: BERT-base-uncased ([CLS] token, 768-d), last 2 layers fine-tuned
  - Fusion: Concat(768+768=1536) -> Linear(1536, 1024) + ReLU + Dropout -> Linear(1024, num_answers)
"""

import logging

import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models.vision_transformer import ViT_B_16_Weights
from transformers import BertModel

from src.configs.vit_bert_concat_config import (
    FREEZE_BERT, IMG_FEAT_DIM, TEXT_FEAT_DIM,
    FUSION_DIM, MLP_HIDDEN, DROPOUT,
    FREEZE_BACKBONE, FREEZE_ENCODER_LAYERS,
    FREEZE_BERT_ENCODER_LAYERS,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Image Encoder
# ---------------------------------------------------------------------------

class ViTEncoder(nn.Module):
    """
    ViT-B/16 feature extractor: returns [CLS] token (768-d).

    Freeze strategy (when FREEZE_BACKBONE=True):
      - conv_proj (patch embedding): frozen
      - pos_embedding: frozen
      - encoder.layers[:FREEZE_ENCODER_LAYERS]: frozen (default: first 8 of 12)
      - encoder.layers[FREEZE_ENCODER_LAYERS:]: trainable (default: last 4)
      - encoder.ln (final LayerNorm): trainable
      - class_token: trainable
    """

    def __init__(
        self,
        freeze_backbone: bool = FREEZE_BACKBONE,
        freeze_encoder_layers: int = FREEZE_ENCODER_LAYERS,
    ) -> None:
        super().__init__()

        # Load ImageNet-pretrained ViT_B_16
        vit = models.vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
        logger.info("ViT-B/16 loaded with ImageNet pretrained weights (IMAGENET1K_V1).")

        # Keep the full ViT minus the classification head
        self.vit = vit

        # Freeze backbone parameters
        if freeze_backbone:
            # Freeze conv_proj
            for param in self.vit.conv_proj.parameters():
                param.requires_grad = False
            # Freeze position embeddings
            self.vit.encoder.pos_embedding.requires_grad_(False)

            # freeze first N encoder blocks
            for i in range(freeze_encoder_layers):
                for param in self.vit.encoder.layers[i].parameters():
                    param.requires_grad = False

            # Count frozen vs trainable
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

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Extract 768-d [CLS] token features.

        Args:
            images: (B, 3, 224, 224) float tensor, ImageNet-normalized.

        Returns:
            features: (B, 768) float tensor.
        """
        # Patch embedding + add class token
        x = self.vit._process_input(images)  # (B, 196, 768)
        n = x.shape[0]
        x = torch.cat(
            [self.vit.class_token.expand(n, -1, -1), x], dim=1
        )                                    # (B, 197, 768)

        # Add position embedding + forward through encoder
        x = self.vit.encoder(x)              # (B, 197, 768)

        # return [CLS] token (index 0)
        return x[:, 0]                       # (B, 768)


# ---------------------------------------------------------------------------
# Text Encoder
# ---------------------------------------------------------------------------

class BERTEncoder(nn.Module):
    """
    BERT-base-uncased question encoder: returns [CLS] token (768-d).
    """
    def __init__(
        self,
        freeze_bert: bool = FREEZE_BERT,
        freeze_bert_layers: int = FREEZE_BERT_ENCODER_LAYERS,
    ) -> None:
        super().__init__()

        self.bert = BertModel.from_pretrained("bert-base-uncased")
        total = sum(p.numel() for p in self.bert.parameters()) / 1e6

        if freeze_bert:
            # freeze embedding layers
            for p in self.bert.embeddings.parameters():
                p.requires_grad = False

            # freeze first N encoder layers
            for i in range(freeze_bert_layers):
                for p in self.bert.encoder.layer[i].parameters():
                    p.requires_grad = False

            n_frozen = sum(p.numel() for p in self.bert.parameters()
                           if not p.requires_grad) / 1e6
            n_train = total - n_frozen
            logger.info(
                "BERT: %.1fM frozen, %.1fM trainable "
                "(embeddings + first %d layers frozen).",
                n_frozen, n_train, freeze_bert_layers,
            )
        else:
            logger.info("BERT: fully trainable (%.1fM params).", total)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            input_ids:      (B, L) token ids from BertTokenizer
            attention_mask: (B, L) 1=real token, 0=padding

        Returns:
            cls_token: (B, 768) [CLS] pooled output.
        """
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.pooler_output


# ---------------------------------------------------------------------------
# Full Model
# ---------------------------------------------------------------------------

class ViT_BERT_Concat(nn.Module):
    """
    ViT-B/16 + BERT + Concat for VizWiz-VQA.

    Image features ([CLS] token, 768) and question features (BERT [CLS], 768)
    are concatenated and passed through an MLP classifier.
    """
    def __init__(
        self,
        vocab_size: int = None,       # kept for API compatibility, unused
        num_answers: int = None,
        freeze_backbone: bool = FREEZE_BACKBONE,
        freeze_bert: bool = FREEZE_BERT,
        freeze_bert_layers: int = FREEZE_BERT_ENCODER_LAYERS,
        mlp_hidden: int = MLP_HIDDEN,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()

        self.image_encoder = ViTEncoder(
            freeze_backbone=freeze_backbone,
            freeze_encoder_layers=FREEZE_ENCODER_LAYERS,
        )
        self.text_encoder = BERTEncoder(
            freeze_bert=FREEZE_BERT,
            freeze_bert_layers=freeze_bert_layers,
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
        """
        Forward pass.

        Args:
            images:         (B, 3, 224, 224)
            input_ids:      (B, L) BERT token ids
            attention_mask: (B, L) BERT attention mask

        Returns:
            logits: (B, num_answers)
        """
        img_feat = self.image_encoder(images)                    # (B, 768)
        txt_feat = self.text_encoder(input_ids, attention_mask)  # (B, 768)
        fusion_in = torch.cat([img_feat, txt_feat], dim=1)       # (B, 1536)
        logits = self.fusion(fusion_in)
        return logits
