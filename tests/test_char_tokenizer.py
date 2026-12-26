import random

import pytest
import torch

from land_of_stories.tokenizer.char_tokenizer import CharTokenizer

CORPUS = (
    "In the beginning God created the heaven and the earth.\n"
    "And the earth was without form, and void; and darkness was upon the face of the deep.\n"
    "And God said, Let there be light: and there was light!\n"
    "Who hath believed our report? and to whom is the arm of the LORD revealed?\n"
    "I'm\n"
)


@pytest.mark.parametrize(
    "text",
    [
        "In the beginning God created the heaven and the earth.",
        "L",
        "\n",
        "Let there be light: and there was light!",
        CORPUS,
    ],
)
def test_round_trip_in_vocab(text):
    tokenizer = CharTokenizer(CORPUS)
    assert tokenizer.decode(tokenizer.encode(text).tolist()) == text


def test_round_trip_through_from_vocab():
    tokenizer = CharTokenizer(CORPUS)
    rebuilt = CharTokenizer.from_vocab(tokenizer.itos)

    ids = tokenizer.encode(CORPUS)
    assert torch.equal(rebuilt.encode(CORPUS), ids)
    assert rebuilt.decode(ids.tolist()) == CORPUS


def test_vocab_is_deterministic_with_unk_first():
    tokenizer = CharTokenizer(CORPUS)
    chars = list(CORPUS)
    random.Random(0).shuffle(chars)
    shuffled = CharTokenizer("".join(chars))

    assert tokenizer.unk_id == 0
    assert tokenizer.itos[0] == CharTokenizer.UNK_TOKEN
    assert tokenizer.vocab_size == len(set(CORPUS)) + 1
    assert shuffled.itos == tokenizer.itos
    assert torch.equal(shuffled.encode(CORPUS), tokenizer.encode(CORPUS))


def test_out_of_vocab_chars_do_not_round_trip():
    tokenizer = CharTokenizer(CORPUS)
    ids = tokenizer.encode("God~")

    assert ids[-1].item() == tokenizer.unk_id
    assert tokenizer.decode(ids.tolist()) == "God<unk>"


def test_decode_rejects_invalid_ids():
    tokenizer = CharTokenizer(CORPUS)
    with pytest.raises(ValueError):
        tokenizer.decode([-1])
    with pytest.raises(ValueError):
        tokenizer.decode([tokenizer.vocab_size])


def test_encode_empty_string_returns_integer_ids():
    assert CharTokenizer(CORPUS).encode("").dtype == torch.long
