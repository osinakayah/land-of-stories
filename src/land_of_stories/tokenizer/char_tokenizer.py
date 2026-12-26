import torch


class CharTokenizer:
    UNK_TOKEN = "<unk>"

    def __init__(self, text: str):
        chars = [self.UNK_TOKEN] + sorted(set(text))
        self.stoi = {single_char: i for i, single_char in enumerate(chars)}
        self.itos = chars
        self.unk_id = self.stoi[self.UNK_TOKEN]

    def encode(self, text: str) -> torch.Tensor:
        return torch.tensor([self.stoi.get(c, self.unk_id) for c in text], dtype=torch.long)

    def decode(self, token_ids: list[int]) -> str:
        n = len(self.itos)
        for i in token_ids:
            if not 0 <= i < n:
                raise ValueError(f"Invalid token id: {i}")
        return "".join(self.itos[i] for i in token_ids)

    @classmethod
    def from_vocab(cls, itos: list[str]) -> "CharTokenizer":
        tok = cls.__new__(cls)
        tok.itos = list(itos)
        tok.stoi = {c: i for i, c in enumerate(tok.itos)}
        tok.unk_id = tok.stoi[cls.UNK_TOKEN]
        return tok
    @property
    def vocab_size(self) -> int:
        return len(self.stoi)
