import logging

import torch
import torch.nn as nn
from transformers import BertModel

logger = logging.getLogger(__name__)


class BERTEncoder(nn.Module):
    """
    BERT-base-uncased question encoder: returns [CLS] pooled output (768-d).

    Args:
        freeze_bert:        if True, freeze embeddings + first N layers.
        freeze_bert_layers: number of encoder layers to freeze (out of 12).
    """

    def __init__(
        self,
        freeze_bert: bool = True,
        freeze_bert_layers: int = 10,
    ) -> None:
        super().__init__()

        self.bert = BertModel.from_pretrained("bert-base-uncased")
        total = sum(p.numel() for p in self.bert.parameters()) / 1e6

        if freeze_bert:
            for p in self.bert.embeddings.parameters():
                p.requires_grad = False
            for i in range(freeze_bert_layers):
                for p in self.bert.encoder.layer[i].parameters():
                    p.requires_grad = False
            n_frozen = sum(p.numel() for p in self.bert.parameters()
                           if not p.requires_grad) / 1e6
            n_train = total - n_frozen
            logger.info(
                "Text encoder: BERT-base-uncased | %.1fM frozen, %.1fM trainable (first %d layers frozen).",
                n_frozen, n_train, freeze_bert_layers,
            )
        else:
            logger.info("Text encoder: BERT-base-uncased | fully trainable (%.1fM params).", total)

        self.output_dim = 768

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
