from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class StableADRModel(nn.Module):
    def __init__(
        self,
        n_drugs: int,
        n_indis: int,
        demo_dim: int,
        n_labels: int,
        emb_dim: int = 256,
        hidden: int = 512,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()

        self.drug_emb = nn.EmbeddingBag(n_drugs, emb_dim, mode="mean")
        self.indi_emb = nn.EmbeddingBag(n_indis, emb_dim, mode="mean")

        self.norm_drug = nn.LayerNorm(emb_dim)
        self.norm_indi = nn.LayerNorm(emb_dim)

        input_dim = emb_dim * 2 + demo_dim
        self.fc1 = nn.Linear(input_dim, hidden)
        self.norm1 = nn.LayerNorm(hidden)
        self.dropout1 = nn.Dropout(dropout)

        self.fc2 = nn.Linear(hidden, hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.dropout2 = nn.Dropout(dropout)

        self.fc3 = nn.Linear(hidden, hidden // 2)
        self.norm3 = nn.LayerNorm(hidden // 2)
        self.dropout3 = nn.Dropout(dropout)

        self.out = nn.Linear(hidden // 2, n_labels)

    def forward(
        self,
        drug_flat: torch.Tensor,
        drug_off: torch.Tensor,
        indi_flat: torch.Tensor,
        indi_off: torch.Tensor,
        demo: torch.Tensor,
    ) -> torch.Tensor:
        d = self.norm_drug(self.drug_emb(drug_flat, drug_off))
        i = self.norm_indi(self.indi_emb(indi_flat, indi_off))
        x = torch.cat([d, i, demo], dim=1)

        h = self.fc1(x)
        h = self.norm1(h)
        h = F.relu(h)
        h = self.dropout1(h)

        h2 = self.fc2(h)
        h2 = self.norm2(h2)
        h2 = F.relu(h2 + h)
        h2 = self.dropout2(h2)

        h3 = self.fc3(h2)
        h3 = self.norm3(h3)
        h3 = F.relu(h3)
        h3 = self.dropout3(h3)

        return self.out(h3)
