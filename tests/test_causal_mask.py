import pytest
import torch

from land_of_stories.models.multi_head_attention import MultiHeadAttention
from land_of_stories.models.transformer import BibleGenerator

B, S, D, HEADS, LAYERS, VOCAB = 2, 16, 32, 4, 2, 64
POSITIONS = [0, 1, S // 2, S - 2]


def make_attention() -> MultiHeadAttention:
    torch.manual_seed(0)
    return MultiHeadAttention(D, HEADS)


def make_model() -> BibleGenerator:
    torch.manual_seed(0)
    model = BibleGenerator(LAYERS, D, VOCAB, S, HEADS, dropout=0.5)
    # Dropout would make two forward passes differ even with identical inputs.
    model.eval()
    return model


@pytest.mark.parametrize("t", POSITIONS)
def test_attention_ignores_future_positions(t):
    attention = make_attention()
    x = torch.randn(B, S, D)
    x2 = x.clone()
    x2[:, t + 1 :] = torch.randn(B, S - t - 1, D)

    with torch.no_grad():
        out, out2 = attention(x), attention(x2)

    torch.testing.assert_close(out[:, : t + 1], out2[:, : t + 1])


@pytest.mark.parametrize("t", POSITIONS)
def test_attention_uses_current_position(t):
    attention = make_attention()
    x = torch.randn(B, S, D)
    x2 = x.clone()
    x2[:, t] = torch.randn(B, D)

    with torch.no_grad():
        out, out2 = attention(x), attention(x2)

    torch.testing.assert_close(out[:, :t], out2[:, :t])
    assert (out[:, t:] - out2[:, t:]).abs().amax(dim=-1).gt(1e-4).all()


@pytest.mark.parametrize("t", POSITIONS)
def test_model_ignores_future_tokens(t):
    model = make_model()
    tokens = torch.randint(0, VOCAB, (B, S))
    tokens2 = tokens.clone()
    tokens2[:, t + 1 :] = (tokens[:, t + 1 :] + 1) % VOCAB

    with torch.no_grad():
        logits, logits2 = model(tokens), model(tokens2)

    torch.testing.assert_close(logits[:, : t + 1], logits2[:, : t + 1])


@pytest.mark.parametrize("t", POSITIONS)
def test_model_uses_current_token(t):
    model = make_model()
    tokens = torch.randint(0, VOCAB, (B, S))
    tokens2 = tokens.clone()
    tokens2[:, t] = (tokens[:, t] + 1) % VOCAB

    with torch.no_grad():
        logits, logits2 = model(tokens), model(tokens2)

    torch.testing.assert_close(logits[:, :t], logits2[:, :t])
    assert (logits[:, t:] - logits2[:, t:]).abs().amax(dim=-1).gt(1e-4).all()
