import math

import torch
from torch import nn
class MultiHeadAttention(nn.Module):
    def __init__(self, embedding_dim: int, num_heads: int):
        super().__init__()
        head_dim = embedding_dim // num_heads
        self.linear_q = nn.Linear(in_features=embedding_dim, out_features=embedding_dim)
        self.linear_k = nn.Linear(in_features=embedding_dim, out_features=embedding_dim)
        self.linear_v = nn.Linear(in_features=embedding_dim, out_features=embedding_dim)
        self.linear_o = nn.Linear(in_features=embedding_dim, out_features=embedding_dim)

        self.num_heads = num_heads
        self.head_dim = head_dim
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.linear_q(x)
        k = self.linear_k(x)
        v = self.linear_v(x)

        batch, seq = x.size(0), x.size(1)

        # (batch, seq, num_head, dim)
        q = q.reshape(batch, seq, self.num_heads, self.head_dim)
        k = k.reshape(batch, seq, self.num_heads, self.head_dim)
        v = v.reshape(batch, seq, self.num_heads, self.head_dim)

        q = q.transpose(1, 2) # (batch, num_head, seq, dim)
        k = k.transpose(1, 2) # (batch, num_head, seq, dim)
        v = v.transpose(1, 2) # (batch, num_head, seq, dim)

        k = k.transpose(-2, -1) # (batch, num_head, dim, seq)

        attention = torch.matmul(q, k) # (batch, num_head, seq, seq)
        attention = attention/math.sqrt(self.head_dim)


        # Create causal mask
        mask = torch.triu(
            torch.ones(seq, seq, device=x.device, dtype=torch.bool),
            diagonal=1
        )  # (S, S)

        # Mask future tokens
        attention = attention.masked_fill(mask, float("-inf"))


        attention = torch.softmax(attention, dim=-1)
        output = torch.matmul(attention, v) # (batch, num_head, seq, dim)
        output = output.transpose(1, 2) # (batch, seq, num_head, dim)
        output = output.reshape(batch, seq, -1) # (batch, seq, embedding_dim)
        return self.linear_o(output)