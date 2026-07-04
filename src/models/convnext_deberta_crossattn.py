"""
ConvNeXt-Base + DeBERTa-v3 + Cross-Attention model for VizWiz-VQA.

Architecture:
  - Image: ConvNeXt-B (spatial features, 1024-d at each of 7x7=49 positions),
           features partially frozen
  - Question: DeBERTa-v3-base (full token sequence, 768-d), last 2 layers fine-tuned
  - Fusion: text tokens attend over 49 spatial image tokens
            -> self-attention among text tokens
            -> FFN -> take [CLS] -> MLP classifier
"""

import logging

import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models.convnext import ConvNeXt_Base_Weights
from transformers import DebertaV2Model

from src.configs.convnext_deberta_crossattn_config import (
    FREEZE_DEBERTA, IMG_FEAT_DIM, TEXT_FEAT_DIM, DROPOUT,
    FREEZE_BACKBONE, FREEZE_ENCODER_LAYERS,
    FREEZE_DEBERTA_ENCODER_LAYERS,
    D_MODEL, NHEAD, D_FFN, MLP_HIDDEN, CROSS_ATTN_DROPOUT,
    NUM_LAYERS,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Image Encoder
# ---------------------------------------------------------------------------

class ConvNeXtEncoder(nn.Module):
    """
    ConvNeXt-B feature extractor: returns spatial feature map (B, 1024, 7, 7).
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

        # Keep features only (spatial feature map), discard avgpool & classification head
        self.features = convnext.features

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
            n_total = sum(p.numel() for p in self.features.parameters()) / 1e6
            logger.info("ConvNeXt spatial: fully trainable (%.1fM params).", n_total)

        self.output_dim = IMG_FEAT_DIM  # 1024

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Extract 1024-d pooled features.

        Args:
            images: (B, 3, 224, 224) float tensor, ImageNet-normalized.

        Returns:
            features: (B, C, H, W) spatial feature map (C=1024, H=W=7)
        """
        x = self.features(images)   # (B, 1024, 7, 7)
        return x


# ---------------------------------------------------------------------------
# Text Encoder
# ---------------------------------------------------------------------------
    
class DeBERTaEncoder(nn.Module):
    """
    DeBERTa-v3-base question encoder: returns full token sequence (B, L, 768).
    """
    def __init__(
        self, 
        freeze_deberta: bool = FREEZE_DEBERTA,
        freeze_deberta_layers: int = FREEZE_DEBERTA_ENCODER_LAYERS,
    ) -> None:
        super().__init__()

        self.deberta = DebertaV2Model.from_pretrained("microsoft/deberta-v3-base")
        logger.info("DeBERTa-v3-base loaded with pretrained weights (microsoft/deberta-v3-base).")
        total = sum(p.numel() for p in self.deberta.parameters()) / 1e6

        if freeze_deberta:
            # freeze embedding layers
            for p in self.deberta.embeddings.parameters():
                p.requires_grad = False

            # freeze first N encoder layers
            for i in range(freeze_deberta_layers):
                for p in self.deberta.encoder.layer[i].parameters():
                    p.requires_grad = False
            
            n_frozen = sum(p.numel() for p in self.deberta.parameters()
                           if not p.requires_grad) / 1e6
            n_train = total - n_frozen
            logger.info(
                "DeBERTa: %.1fM frozen, %.1fM trainable "
                "(embeddings + first %d layers frozen).",
                n_frozen, n_train, freeze_deberta_layers,
            )
        else:
            logger.info("DeBERTa: fully trainable (%.1fM params).", total)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            input_ids:      (B, L) token ids from AutoTokenizer
            attention_mask: (B, L) 1=real token, 0=padding

        Returns:
            serial tokens: (B, L, 768) 
        """
        outputs = self.deberta(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.last_hidden_state    # (B, L, 768)


# ---------------------------------------------------------------------------
# Cross-Attention Layer (one stacked block)
# ---------------------------------------------------------------------------

class CrossAttnLayer(nn.Module):
    """
    Pure MCAN-style fusion layer: all inputs and outputs are d_model.
    Image K/V are re-projected per layer (standard transformer practice).
    """
    def __init__(
        self,
        d_model: int,
        nhead: int,
        d_ffn: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)

        self.cross_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True,
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)

        self.self_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True,
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout2 = nn.Dropout(dropout)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ffn),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(d_ffn, d_model),
        )
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout3 = nn.Dropout(dropout)

    def forward(
        self,
        txt_feat: torch.Tensor,
        img_tokens: torch.Tensor,
        text_mask: torch.Tensor,
    ) -> torch.Tensor:
        q = self.q_proj(txt_feat)
        k = self.k_proj(img_tokens)
        v = self.v_proj(img_tokens)

        cross_out, _ = self.cross_attn(q, k, v)
        x = self.norm1(txt_feat + self.dropout1(cross_out))

        key_padding_mask = ~text_mask.bool()
        self_out, _ = self.self_attn(x, x, x, key_padding_mask=key_padding_mask)
        x = self.norm2(x + self.dropout2(self_out))

        ffn_out = self.ffn(x)
        x = self.norm3(x + self.dropout3(ffn_out))
        return x


# ---------------------------------------------------------------------------
# Cross-Attention Fusion (stacked)
# ---------------------------------------------------------------------------
    
class CrossAttentionFusion(nn.Module):
    """
    Multi-head cross-attention fusion: projects both modalities to d_model,
    then stacks pure MCAN layers.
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
            "CrossAttentionFusion: d_model=%d, nhead=%d, d_ffn=%d, num_layers=%d, "
            "cross_attn_dropout=%.2f, classifier_dropout=%.2f, mlp_hidden=%d",
            d_model, nhead, d_ffn, num_layers, cross_attn_dropout, dropout, mlp_hidden,
        )

        self.txt_proj = nn.Linear(txt_dim, d_model)
        self.img_proj = nn.Linear(img_dim, d_model)
        self.img_pos_embed = nn.Parameter(torch.empty(1, 49, d_model))

        self.layers = nn.ModuleList([
            CrossAttnLayer(
                d_model=d_model, nhead=nhead, d_ffn=d_ffn,
                dropout=cross_attn_dropout,
            )
            for _ in range(num_layers)
        ])

        self.classifier = nn.Sequential(
            nn.Linear(d_model, mlp_hidden),
            nn.ReLU(inplace=True),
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

        for block in self.layers:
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
        img_tokens = img_feat.view(B, C, H * W).permute(0, 2, 1)   # (B, 49, C)
        img_tokens = self.img_proj(img_tokens) + self.img_pos_embed  # (B, 49, d_model)
        x = self.txt_proj(txt_feat)                                   # (B, L, d_model)

        for layer in self.layers:
            x = layer(x, img_tokens, text_mask)

        cls_token = x[:, 0, :]
        return self.classifier(cls_token)


# ---------------------------------------------------------------------------
# Full Model
# ---------------------------------------------------------------------------

class ConvNeXt_DeBERTa_CrossAttention(nn.Module):
    """
    ConvNeXt-B + DeBERTa-v3 + Cross-Attention 完整模型。

    Architecture:
      Image  -> ConvNeXt-B -> spatial feature map (B, 1024, 7, 7)
      Text   -> DeBERTa-v3 -> token sequence (B, L, 768)
      Fusion -> CrossAttentionFusion -> logits (B, num_answers)
    """
    def __init__(
        self,
        vocab_size: int = None,       # keep para, useless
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

        # visual encoder
        self.image_encoder = ConvNeXtEncoder(
            freeze_backbone=freeze_backbone,
            freeze_encoder_layers=freeze_encoder_layers,
        )
        # text encoder
        self.text_encoder = DeBERTaEncoder(
            freeze_deberta=freeze_deberta, 
            freeze_deberta_layers=freeze_deberta_layers,
        )
        # fusion encoder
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
        """
        Forward pass.

        Args:
            images:         (B, 3, 224, 224)
            input_ids:      (B, L) token ids
            attention_mask: (B, L) attention mask

        Returns:
            logits: (B, num_answers)
        """
        img_feats = self.image_encoder(images)                       # (B, 1024, 7, 7)
        text_tokens = self.text_encoder(input_ids, attention_mask)  # (B, L, 768)
        logits =  self.fusion(img_feats, text_tokens, attention_mask)
        return logits