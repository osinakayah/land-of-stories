import torch
from torch import nn


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, embedding_dim: int, max_len: int):
        super().__init__()
        if embedding_dim % 2 != 0:
            raise ValueError("embedding_dim must be divisible by 2")
        indices = torch.arange(0, embedding_dim, 2)
        exponents = -indices / embedding_dim
        frequencies = torch.pow(10000, exponents)
        positions = torch.arange(max_len).unsqueeze(1)
        angles = frequencies * positions
        pe = torch.zeros(max_len, embedding_dim)
        pe[:, 0::2] = torch.sin(angles)
        pe[:, 1::2] = torch.cos(angles)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_length = x.size(1)
        return x + self.pe[:seq_length]
