from pathlib import Path

import torch

from land_of_stories.device import resolve_device
from land_of_stories.models.transformer import BibleGenerator
from land_of_stories.tokenizer.char_tokenizer import CharTokenizer


def load_for_inference(path: Path, device: torch.device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]["model"]
    tokenizer = CharTokenizer.from_vocab(ckpt["vocab"])
    state = ckpt["model"]
    # Training sizes the positional table from data.sequence_length, not model.max_sequence_length.
    context_len = state["transformer.input_embedding.position_embedding.embedding.weight"].shape[0]
    model = BibleGenerator(
        cfg["num_layers"], cfg["embedding_dim"], tokenizer.vocab_size, context_len, cfg["num_heads"], cfg.get("dropout", 0.0)
    )
    model.load_state_dict(state)
    model.to(device).eval()
    print(f"Loaded {path} | epochs={ckpt['completed_epochs']} step={ckpt['global_step']} | device={device}")
    return model, tokenizer, context_len


@torch.no_grad()
def generate(model, tokenizer, context_len, prompt, max_new_tokens=300, temperature=0.8, top_k=None):
    device = next(model.parameters()).device
    ids = tokenizer.encode(prompt).long().unsqueeze(0).to(device)
    for _ in range(max_new_tokens):
        logits = model(ids[:, -context_len:])[:, -1, :]
        logits[:, tokenizer.unk_id] = float("-inf")
        if temperature == 0:
            next_id = logits.argmax(dim=-1, keepdim=True)
        else:
            logits = logits / temperature
            if top_k is not None:
                kth = torch.topk(logits, top_k).values[:, -1, None]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            next_id = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1)
        ids = torch.cat([ids, next_id], dim=1)
    return tokenizer.decode(ids[0].tolist())


def start_inference(
    checkpoint: Path,
    prompt: str,
    max_new_tokens: int = 500,
    temperature: float = 0.3,
    top_k: int | None = 20,
    seed: int = 0,
    device: str = "auto",
) -> None:
    model, tokenizer, context_len = load_for_inference(checkpoint, resolve_device(device))
    torch.manual_seed(seed)
    print(generate(model, tokenizer, context_len, prompt, max_new_tokens, temperature, top_k))
