import logging

import torch
import torch.nn as nn
from transformers import DistilBertModel

logger = logging.getLogger(__name__)


class DistilBERTEncoder(nn.Module):
    """
    DistilBERT-base-uncased question encoder: returns [CLS] token (768-d).

    Args:
        freeze_distilbert:        if True, freeze embeddings + first N layers.
        freeze_distilbert_layers: number of transformer layers to freeze (out of 6).
    """

    def __init__(
        self,
        freeze_distilbert: bool = True,
        freeze_distilbert_layers: int = 4,
    ) -> None:
        super().__init__()

        self.distilbert = DistilBertModel.from_pretrained("distilbert-base-uncased")
        total = sum(p.numel() for p in self.distilbert.parameters()) / 1e6

        if freeze_distilbert:
            for p in self.distilbert.embeddings.parameters():
                p.requires_grad = False
            for i in range(freeze_distilbert_layers):
                for p in self.distilbert.transformer.layer[i].parameters():
                    p.requires_grad = False
            n_frozen = sum(p.numel() for p in self.distilbert.parameters()
                           if not p.requires_grad) / 1e6
            n_train = total - n_frozen
            logger.info(
                "Text encoder: DistilBERT-base-uncased | %.1fM frozen, %.1fM trainable (first %d layers frozen).",
                n_frozen, n_train, freeze_distilbert_layers,
            )
        else:
            logger.info("Text encoder: DistilBERT-base-uncased | fully trainable (%.1fM params).", total)

        self.output_dim = 768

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
            cls_token: (B, 768) [CLS] from last_hidden_state.
        """
        outputs = self.distilbert(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.last_hidden_state[:, 0, :]
