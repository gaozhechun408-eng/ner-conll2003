from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torchcrf import CRF


class BiLSTMCRF(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_tags: int = 9,
        embedding_dim: int = 100,
        hidden_dim: int = 256,
        num_layers: int = 1,
        dropout: float = 0.3,
        padding_idx: int = 0,
        pretrained_embeddings: torch.Tensor | None = None,
        freeze_embeddings: bool = False,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=padding_idx,
        )
        if pretrained_embeddings is not None:
            if pretrained_embeddings.shape != self.embedding.weight.shape:
                raise ValueError("Pretrained embedding matrix has the wrong shape.")
            with torch.no_grad():
                self.embedding.weight.copy_(pretrained_embeddings)
        self.embedding.weight.requires_grad = not freeze_embeddings

        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.classifier = nn.Linear(hidden_dim * 2, num_tags)
        self.crf = CRF(num_tags, batch_first=True)

    def emissions(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        embedded = self.dropout(self.embedding(input_ids))
        if attention_mask is None:
            hidden, _ = self.lstm(embedded)
        else:
            lengths = attention_mask.sum(dim=1).cpu()
            packed = pack_padded_sequence(embedded, lengths, batch_first=True, enforce_sorted=False)
            packed_hidden, _ = self.lstm(packed)
            hidden, _ = pad_packed_sequence(
                packed_hidden, batch_first=True, total_length=input_ids.size(1)
            )
        hidden = self.dropout(hidden)
        return self.classifier(hidden)

    def loss(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        tags: torch.Tensor,
    ) -> torch.Tensor:
        mask = attention_mask.bool()
        emissions = self.emissions(input_ids, mask)
        return -self.crf(emissions, tags, mask=mask, reduction="mean")

    def decode(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> list[list[int]]:
        mask = attention_mask.bool()
        emissions = self.emissions(input_ids, mask)
        return self.crf.decode(emissions, mask=mask)
