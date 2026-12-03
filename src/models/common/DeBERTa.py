import logging

import torch
import torch.nn as nn
from transformers import DebertaV2Model

logger = logging.getLogger(__name__)


class DeBERTaEncoder(nn.Module):
    """
    DeBERTa-v3-base question encoder.

    Args:
        freeze_deberta:        if True, freeze embeddings + first N layers.
        freeze_deberta_layers: number of encoder layers to freeze (out of 12).
        return_cls:            if True, return [CLS] token (B, 768);
                               if False, return full token sequence (B, L, 768).
    """

    def __init__(
        self,
        freeze_deberta: bool = True,
        freeze_deberta_layers: int = 10,
        return_cls: bool = True,
    ) -> None:
        super().__init__()

        self.deberta = DebertaV2Model.from_pretrained("microsoft/deberta-v3-base")
        self.return_cls = return_cls
        total = sum(p.numel() for p in self.deberta.parameters()) / 1e6

        if freeze_deberta:
            for p in self.deberta.embeddings.parameters():
                p.requires_grad = False
            for i in range(freeze_deberta_layers):
                for p in self.deberta.encoder.layer[i].parameters():
                    p.requires_grad = False
            n_frozen = sum(p.numel() for p in self.deberta.parameters()
                           if not p.requires_grad) / 1e6
            n_train = total - n_frozen
            logger.info(
                "Text encoder: DeBERTa-v3-base | %.1fM frozen, %.1fM trainable (first %d layers frozen).",
                n_frozen, n_train, freeze_deberta_layers,
            )
        else:
            logger.info("Text encoder: DeBERTa-v3-base | fully trainable (%.1fM params).", total)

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
            if return_cls: (B, 768) [CLS] token.
            else:         (B, L, 768) full token sequence.
        """
        outputs = self.deberta(input_ids=input_ids, attention_mask=attention_mask)
        if self.return_cls:
            return outputs.last_hidden_state[:, 0, :]
        return outputs.last_hidden_state
