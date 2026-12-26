import torch
from torch import nn

from land_of_stories.models.transformer_block import TransformBlock
from land_of_stories.tokenizer.input_embedding import InputEmbedding


class Transformer(nn.Module):
    def __init__(
        self, num_layers: int, embedding_dim: int, vocab_size: int, max_seq_len: int, num_heads: int, dropout: float
    ):
        super().__init__()
        self.input_embedding = InputEmbedding(vocab_size, embedding_dim, max_seq_len)
        self.layers = nn.ModuleList([TransformBlock(embedding_dim, num_heads, dropout) for _ in range(num_layers)])
        self.fc = nn.Sequential(
            nn.Linear(embedding_dim, 4 * embedding_dim), nn.GELU(), nn.Linear(4 * embedding_dim, vocab_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_embedding(x)  # (B, S) -> (B, S, D)
        for layer in self.layers:
            x = layer(x)
        out = self.fc(x)
        return out


class BibleGenerator(nn.Module):
    def __init__(
        self,
        num_layers: int,
        embedding_dim: int,
        vocab_size: int,
        max_seq_len: int,
        num_heads: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.transformer = Transformer(num_layers, embedding_dim, vocab_size, max_seq_len, num_heads, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.transformer(x)
        return x
