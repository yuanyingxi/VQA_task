"""
ConvNeXt-Base + DeBERTa-v3 + Cross-Attention (MCAN-ed) model for VizWiz-VQA.

Architecture:
  - Image: ConvNeXt-B (spatial features, 1024-d at each of 7x7=49 positions),
           features partially frozen
  - Question: DeBERTa-v3-base (full token sequence, 768-d), last 2 layers fine-tuned
  - Fusion: MCAN-ed (encoder-decoder) style
      * Image tokens -> N x (Self-Attention + FFN)  [encoder]
      * Text tokens  -> N x (Self-Attention + Cross-Attention + FFN)  [decoder]
      * Text [CLS] -> MLP classifier

Key differences from the previous (broken) version:
  1. Image features are refined through self-attention layers (encoder),
     not just used as static K/V.
  2. Removed redundant q_proj/k_proj/v_proj — MultiheadAttention already
     has built-in in_proj_weight.
  3. Pre-norm architecture for training stability.
  4. GELU activation (standard for transformers) instead of ReLU.
"""

import logging

import torch
import torch.nn as nn

from src.configs.convnext_deberta_crossattn_config import (
    FREEZE_DEBERTA, IMG_FEAT_DIM, TEXT_FEAT_DIM, DROPOUT,
    FREEZE_BACKBONE, FREEZE_ENCODER_LAYERS,
    FREEZE_DEBERTA_ENCODER_LAYERS,
    D_MODEL, NHEAD, D_FFN, MLP_HIDDEN, CROSS_ATTN_DROPOUT,
    NUM_LAYERS,
)
from src.models.common.ConvNeXt import ConvNeXtEncoder
from src.models.common.DeBERTa import DeBERTaEncoder

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Image Encoder Layer (Self-Attention + FFN, pre-norm)
# ---------------------------------------------------------------------------

class ImageEncoderLayer(nn.Module):
    """
    Transformer encoder layer for image tokens.
    Pre-norm: LayerNorm -> Attention -> Residual, then LayerNorm -> FFN -> Residual.
    """
    def __init__(self, d_model: int, nhead: int, d_ffn: int, dropout: float) -> None:
        super().__init__()
        # Self-attention
        self.sa_norm = nn.LayerNorm(d_model)
        self.sa = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True,
        )
        self.sa_dropout = nn.Dropout(dropout)

        # FFN
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ffn),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ffn, d_model),
        )
        self.ffn_dropout = nn.Dropout(dropout)

    def forward(self, img_tokens: torch.Tensor) -> torch.Tensor:
        # Self-attention (pre-norm)
        normed = self.sa_norm(img_tokens)
        sa_out, _ = self.sa(normed, normed, normed)
        img_tokens = img_tokens + self.sa_dropout(sa_out)

        # FFN (pre-norm)
        normed = self.ffn_norm(img_tokens)
        ffn_out = self.ffn(normed)
        img_tokens = img_tokens + self.ffn_dropout(ffn_out)

        return img_tokens


# ---------------------------------------------------------------------------
# Text Decoder Layer (Self-Attention + Cross-Attention + FFN, pre-norm)
# ---------------------------------------------------------------------------

class TextDecoderLayer(nn.Module):
    """
    Transformer decoder layer for text tokens.
    Pre-norm: SA -> CA(text->image) -> FFN, each with residual connection.
    """
    def __init__(self, d_model: int, nhead: int, d_ffn: int, dropout: float) -> None:
        super().__init__()
        # Self-attention
        self.sa_norm = nn.LayerNorm(d_model)
        self.sa = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True,
        )
        self.sa_dropout = nn.Dropout(dropout)

        # Cross-attention: text queries image
        self.ca_norm = nn.LayerNorm(d_model)
        self.ca = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True,
        )
        self.ca_dropout = nn.Dropout(dropout)

        # FFN
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ffn),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ffn, d_model),
        )
        self.ffn_dropout = nn.Dropout(dropout)

    def forward(
        self,
        txt_feat: torch.Tensor,
        img_tokens: torch.Tensor,
        text_mask: torch.Tensor,
    ) -> torch.Tensor:
        key_padding_mask = ~text_mask.bool()

        # Self-attention (pre-norm)
        normed = self.sa_norm(txt_feat)
        sa_out, _ = self.sa(
            normed, normed, normed, key_padding_mask=key_padding_mask,
        )
        txt_feat = txt_feat + self.sa_dropout(sa_out)

        # Cross-attention: text queries image (pre-norm)
        normed = self.ca_norm(txt_feat)
        ca_out, _ = self.ca(normed, img_tokens, img_tokens)
        txt_feat = txt_feat + self.ca_dropout(ca_out)

        # FFN (pre-norm)
        normed = self.ffn_norm(txt_feat)
        ffn_out = self.ffn(normed)
        txt_feat = txt_feat + self.ffn_dropout(ffn_out)

        return txt_feat


# ---------------------------------------------------------------------------
# MCAN-ed Fusion (Image encoder stack + Text decoder stack)
# ---------------------------------------------------------------------------

class CrossAttentionFusion(nn.Module):
    """
    MCAN-ed (encoder-decoder) fusion:
      - Image tokens go through N encoder layers (SA + FFN)
      - Text tokens go through N decoder layers (SA + CA + FFN)
      - Text [CLS] token -> MLP classifier

    Both modalities are projected to d_model and refined through layers.
    """
    def __init__(
        self,
        num_answers: int,
        d_model: int = D_MODEL,
        nhead: int = NHEAD,
        d_ffn: int = D_FFN,
        num_layers: int = NUM_LAYERS,
        dropout: float = DROPOUT,
        cross_attn_dropout: float = CROSS_ATTN_DROPOUT,
        mlp_hidden: int = MLP_HIDDEN,
        txt_dim: int = TEXT_FEAT_DIM,
        img_dim: int = IMG_FEAT_DIM,
    ) -> None:
        super().__init__()

        logger.info(
            "CrossAttentionFusion (MCAN-ed): d_model=%d, nhead=%d, d_ffn=%d, "
            "num_layers=%d, cross_attn_dropout=%.2f, classifier_dropout=%.2f, "
            "mlp_hidden=%d",
            d_model, nhead, d_ffn, num_layers,
            cross_attn_dropout, dropout, mlp_hidden,
        )

        # Projection layers
        self.txt_proj = nn.Linear(txt_dim, d_model)
        self.img_proj = nn.Linear(img_dim, d_model)

        # Learnable positional embedding for 7x7=49 spatial positions
        self.img_pos_embed = nn.Parameter(torch.empty(1, 49, d_model))

        # Image encoder layers (SA + FFN)
        self.img_layers = nn.ModuleList([
            ImageEncoderLayer(
                d_model=d_model, nhead=nhead, d_ffn=d_ffn,
                dropout=cross_attn_dropout,
            )
            for _ in range(num_layers)
        ])

        # Text decoder layers (SA + CA + FFN)
        self.txt_layers = nn.ModuleList([
            TextDecoderLayer(
                d_model=d_model, nhead=nhead, d_ffn=d_ffn,
                dropout=cross_attn_dropout,
            )
            for _ in range(num_layers)
        ])

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(d_model, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, num_answers),
        )

        self._init_weights()

        n_params = sum(p.numel() for p in self.parameters()) / 1e6
        logger.info("CrossAttentionFusion parameters: %.2fM", n_params)

    def _init_weights(self):
        nn.init.trunc_normal_(self.img_pos_embed, std=0.02)

        for layer in [self.txt_proj, self.img_proj]:
            nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None:
                nn.init.constant_(layer.bias, 0.0)

        for layer in self.classifier:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                if layer.bias is not None:
                    nn.init.constant_(layer.bias, 0.0)

        for block in list(self.img_layers) + list(self.txt_layers):
            for module in block.modules():
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        nn.init.constant_(module.bias, 0.0)

    def forward(
        self,
        img_feat: torch.Tensor,
        txt_feat: torch.Tensor,
        text_mask: torch.Tensor,
    ) -> torch.Tensor:
        B, C, H, W = img_feat.shape

        # Image: (B, C, H, W) -> (B, H*W, C) -> (B, 49, d_model)
        img_tokens = img_feat.view(B, C, H * W).permute(0, 2, 1)
        img_tokens = self.img_proj(img_tokens) + self.img_pos_embed

        # Text: (B, L, txt_dim) -> (B, L, d_model)
        x = self.txt_proj(txt_feat)

        # Run through encoder-decoder layers
        for img_layer, txt_layer in zip(self.img_layers, self.txt_layers):
            img_tokens = img_layer(img_tokens)
            x = txt_layer(x, img_tokens, text_mask)

        # Take [CLS] token (first token) for classification
        cls_token = x[:, 0, :]
        return self.classifier(cls_token)


# ---------------------------------------------------------------------------
# Full Model
# ---------------------------------------------------------------------------

class ConvNeXt_DeBERTa_CrossAttention(nn.Module):
    """
    ConvNeXt-B + DeBERTa-v3 + MCAN-ed Cross-Attention full model.

    Architecture:
      Image  -> ConvNeXt-B -> spatial feature map (B, 1024, 7, 7)
      Text   -> DeBERTa-v3 -> token sequence (B, L, 768)
      Fusion -> MCAN-ed (image encoder + text decoder) -> logits (B, num_answers)
    """
    def __init__(
        self,
        vocab_size: int = None,
        num_answers: int = None,
        freeze_backbone: bool = FREEZE_BACKBONE,
        freeze_encoder_layers: int = FREEZE_ENCODER_LAYERS,
        freeze_deberta: bool = FREEZE_DEBERTA,
        freeze_deberta_layers: int = FREEZE_DEBERTA_ENCODER_LAYERS,
        d_model: int = D_MODEL,
        nhead: int = NHEAD,
        d_ffn: int = D_FFN,
        mlp_hidden: int = MLP_HIDDEN,
        dropout: float = DROPOUT,
        cross_attn_dropout: float = CROSS_ATTN_DROPOUT,
    ) -> None:
        super().__init__()

        self.image_encoder = ConvNeXtEncoder(
            freeze_backbone=freeze_backbone,
            freeze_encoder_layers=freeze_encoder_layers,
            spatial_output=True,
        )
        self.text_encoder = DeBERTaEncoder(
            freeze_deberta=freeze_deberta,
            freeze_deberta_layers=freeze_deberta_layers,
            return_cls=False,
        )
        self.fusion = CrossAttentionFusion(
            img_dim=IMG_FEAT_DIM,
            txt_dim=TEXT_FEAT_DIM,
            d_model=d_model,
            nhead=nhead,
            d_ffn=d_ffn,
            mlp_hidden=mlp_hidden,
            num_answers=num_answers,
            dropout=dropout,
            cross_attn_dropout=cross_attn_dropout,
        )

    def forward(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        img_feats = self.image_encoder(images)
        text_tokens = self.text_encoder(input_ids, attention_mask)
        logits = self.fusion(img_feats, text_tokens, attention_mask)
        return logits
