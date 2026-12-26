import torch
from torch import nn

from land_of_stories.models.multi_head_attention import MultiHeadAttention


class TransformBlock(nn.Module):
    def __init__(self, embedding_dim: int, num_head: int, dropout: float):
        super().__init__()
        self.multi_head_attention = MultiHeadAttention(embedding_dim, num_head)
        self.layer_norm = nn.LayerNorm(embedding_dim)
        self.fc = nn.Sequential(
            nn.Linear(embedding_dim, 4 * embedding_dim),
            nn.GELU(),
            nn.Linear(4 * embedding_dim, embedding_dim),
        )
        self.layer_norm2 = nn.LayerNorm(embedding_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.layer_norm(self.dropout(self.multi_head_attention(x)) + x)
        out = self.layer_norm2(self.dropout(self.fc(out)) + out)

        return out
