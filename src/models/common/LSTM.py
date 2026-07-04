import logging

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class LSTMEncoder(nn.Module):
    """
    LSTM question encoder: returns last hidden state (1024-d).

    Args:
        vocab_size:  size of the question word vocabulary.
        embed_dim:   word embedding dimension (default 300).
        hidden_dim:  LSTM hidden size (default 1024).
        padding_idx: padding token index (default 0).
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 300,
        hidden_dim: int = 1024,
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
        self.output_dim = hidden_dim

        logger.info("Text encoder: LSTM (embed=%d, hidden=%d)", embed_dim, hidden_dim)

    def forward(
        self,
        question_indices: torch.Tensor,
        question_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """
        Encode question into a hidden_dim vector.

        Args:
            question_indices:  (B, L) long tensor, padded indices.
            question_lengths:  (B,) int tensor, original lengths before padding.

        Returns:
            last_hidden: (B, hidden_dim) float tensor, last layer's final hidden state.
        """
        emb = self.embedding(question_indices)

        packed = nn.utils.rnn.pack_padded_sequence(
            emb, question_lengths.cpu(), batch_first=True, enforce_sorted=False,
        )
        _, (h_n, _) = self.lstm(packed)
        last_hidden = h_n[-1]
        return last_hidden
