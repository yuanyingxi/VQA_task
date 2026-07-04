"""
ConvNeXt-Base + BERT + Concat model for VizWiz-VQA.

Architecture:
  - Image: ConvNeXt-B (avgpool, 1024-d), features partially frozen
  - Question: BERT-base-uncased ([CLS] token, 768-d), last 2 layers fine-tuned
  - Fusion: Concat(1024+768=1792) -> Linear(1792, 1024) + ReLU + Dropout -> Linear(1024, num_answers)
"""

import logging

import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models.convnext import ConvNeXt_Base_Weights
from transformers import BertModel

from src.configs.convnext_bert_concat_config import (
    FREEZE_BERT, IMG_FEAT_DIM, TEXT_FEAT_DIM,
    FUSION_DIM, MLP_HIDDEN, DROPOUT,
    FREEZE_BACKBONE, FREEZE_ENCODER_LAYERS,
    FREEZE_BERT_ENCODER_LAYERS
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
        logger.info("BERT-base loaded with pretrained weights (bert-base-uncased).")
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
        # outputs.pooler_output = (B, 768) — [CLS] after a linear + Tanh
        return outputs.pooler_output


# ---------------------------------------------------------------------------
# Full Model
# ---------------------------------------------------------------------------

class ConvNeXt_BERT_Concat(nn.Module):
    """
    ConvNeXt-B + BERT + Concat for VizWiz-VQA.

    Image features (avgpool, 1024) and question features (BERT [CLS], 768)
    are concatenated and passed through an MLP classifier.
    """
    def __init__(
        self,
        vocab_size: int = None,       # kept for API compatibility, unused
        num_answers: int = None,
        freeze_backbone: bool = FREEZE_BACKBONE,
        freeze_encoder_layers: int = FREEZE_ENCODER_LAYERS, 
        freeze_bert: bool = FREEZE_BERT, 
        freeze_bert_layers: int = FREEZE_BERT_ENCODER_LAYERS,
        mlp_hidden: int = MLP_HIDDEN,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()

        self.image_encoder = ConvNeXtEncoder(
            freeze_backbone=freeze_backbone,
            freeze_encoder_layers=freeze_encoder_layers,
        )
        self.text_encoder = BERTEncoder(
            freeze_bert=freeze_bert, 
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
        img_feat = self.image_encoder(images)                    # (B, 1024)
        txt_feat = self.text_encoder(input_ids, attention_mask)  # (B, 768)
        fusion_in = torch.cat([img_feat, txt_feat], dim=1)       # (B, 1792)
        logits = self.fusion(fusion_in)
        return logits





