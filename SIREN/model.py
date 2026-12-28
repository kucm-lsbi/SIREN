from __future__ import annotations

from typing import Sequence, Tuple

import torch
import torch.nn as nn


def pad_embeddings(embeddings: Sequence[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
    normalized = [x.unsqueeze(0) if x.ndim == 1 else x for x in embeddings]
    dims = {x.shape[-1] for x in normalized}
    if len(dims) != 1:
        raise ValueError(f"embedding dims differ: {sorted(dims)}")
    max_length = max(x.shape[0] for x in normalized)
    dim = normalized[0].shape[-1]
    padded = torch.zeros(len(normalized), max_length, dim, dtype=torch.float32)
    mask = torch.zeros(len(normalized), max_length, dtype=torch.bool)
    for i, tensor in enumerate(normalized):
        length = tensor.shape[0]
        padded[i, :length] = tensor
        mask[i, :length] = True
    return padded, mask


class MaskedAttentionPool(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, dropout: float) -> None:
        super().__init__()
        self.value_proj = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.attention = nn.Sequential(
            nn.Linear(output_dim, output_dim // 2),
            nn.Tanh(),
            nn.Linear(output_dim // 2, 1, bias=False),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.value_proj(x)
        logits = self.attention(h).squeeze(-1).masked_fill(~mask, -1e4)
        weights = torch.softmax(logits, dim=-1) * mask.float()
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return torch.sum(h * weights.unsqueeze(-1), dim=1)


class ResidualMLPBlock(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(self.norm(x))


class RNALigandInteractionModel(nn.Module):
    def __init__(
        self,
        rna_input_dim: int,
        ligand_input_dim: int,
        hidden_dim: int,
        head_hidden_dim: int,
        dropout: float,
        detach_propensity_encoder: bool = False,
    ) -> None:
        super().__init__()
        self.rna_encoder = MaskedAttentionPool(rna_input_dim, hidden_dim, dropout)
        self.ligand_encoder = MaskedAttentionPool(ligand_input_dim, hidden_dim, dropout)
        self.rna_interaction_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.ligand_interaction_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.interaction_norm = nn.LayerNorm(hidden_dim)
        self.interaction_dropout = nn.Dropout(dropout)
        self.detach_propensity_encoder = bool(detach_propensity_encoder)
        fusion_dim = hidden_dim * 4
        self.fusion_input = nn.Sequential(
            nn.Linear(fusion_dim, head_hidden_dim),
            nn.LayerNorm(head_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.fusion_blocks = nn.Sequential(
            ResidualMLPBlock(head_hidden_dim, head_hidden_dim * 2, dropout),
            ResidualMLPBlock(head_hidden_dim, head_hidden_dim * 2, dropout),
        )
        self.pair_head = nn.Linear(head_hidden_dim, 1)
        self.rna_propensity_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.ligand_propensity_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward_from_encoded(
        self, rna_features: torch.Tensor, ligand_features: torch.Tensor
    ) -> dict:
        interaction = self.interaction_norm(
            self.rna_interaction_proj(rna_features) * self.ligand_interaction_proj(ligand_features)
        )
        interaction = self.interaction_dropout(interaction)
        pair_feature = torch.cat(
            [rna_features, ligand_features, torch.abs(rna_features - ligand_features), interaction],
            dim=-1,
        )
        h = self.fusion_blocks(self.fusion_input(pair_feature))
        propensity_r = rna_features.detach() if self.detach_propensity_encoder else rna_features
        propensity_l = (
            ligand_features.detach() if self.detach_propensity_encoder else ligand_features
        )
        return {
            "pair_logit": self.pair_head(h).squeeze(-1),
            "rna_propensity_logit": self.rna_propensity_head(propensity_r).squeeze(-1),
            "ligand_propensity_logit": self.ligand_propensity_head(propensity_l).squeeze(-1),
        }

    def forward(
        self,
        rna_embedding: torch.Tensor,
        rna_mask: torch.Tensor,
        ligand_embedding: torch.Tensor,
        ligand_mask: torch.Tensor,
    ) -> dict:
        rna_features = self.rna_encoder(rna_embedding, rna_mask)
        ligand_features = self.ligand_encoder(ligand_embedding, ligand_mask)
        return self.forward_from_encoded(rna_features, ligand_features)
