import torch
from torch import nn


class PositionalEmbedding(nn.Module):
    def __init__(self, sequence_length: int, embedding_dim: int):
        super().__init__()
        self.embedding = nn.Embedding(sequence_length, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(x.shape[1], device=x.device)
        position = self.embedding(positions)  # sequence_length, embedding_dim
        return x + position
