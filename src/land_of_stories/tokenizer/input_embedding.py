import torch
from torch import nn

from land_of_stories.tokenizer.sinusoidal_positional_encoding import SinusoidalPositionalEncoding
from land_of_stories.tokenizer.token_embedding import TokenEmbedding


class InputEmbedding(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int, seq_len):
        super().__init__()
        self.token_embedding = TokenEmbedding(vocab_size, embedding_dim)
        self.position_embedding = SinusoidalPositionalEncoding(
            embedding_dim,
            seq_len,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x is (B, S)
        x = self.token_embedding(x)  # (B, S, D)
        return self.position_embedding(x)
