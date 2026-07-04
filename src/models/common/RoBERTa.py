import logging

import torch
import torch.nn as nn
from transformers import RobertaModel

logger = logging.getLogger(__name__)


class RoBERTaEncoder(nn.Module):
    """
    RoBERTa-base question encoder: returns [CLS] token (768-d).

    Args:
        freeze_roberta:        if True, freeze embeddings + first N layers.
        freeze_roberta_layers: number of encoder layers to freeze (out of 12).
    """

    def __init__(
        self,
        freeze_roberta: bool = True,
        freeze_roberta_layers: int = 10,
    ) -> None:
        super().__init__()

        self.roberta = RobertaModel.from_pretrained("FacebookAI/roberta-base")
        total = sum(p.numel() for p in self.roberta.parameters()) / 1e6

        if freeze_roberta:
            for p in self.roberta.embeddings.parameters():
                p.requires_grad = False
            for i in range(freeze_roberta_layers):
                for p in self.roberta.encoder.layer[i].parameters():
                    p.requires_grad = False
            n_frozen = sum(p.numel() for p in self.roberta.parameters()
                           if not p.requires_grad) / 1e6
            n_train = total - n_frozen
            logger.info(
                "Text encoder: RoBERTa-base | %.1fM frozen, %.1fM trainable (first %d layers frozen).",
                n_frozen, n_train, freeze_roberta_layers,
            )
        else:
            logger.info("Text encoder: RoBERTa-base | fully trainable (%.1fM params).", total)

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
        outputs = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.last_hidden_state[:, 0, :]
