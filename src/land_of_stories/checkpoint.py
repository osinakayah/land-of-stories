import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy
import torch
from torch import nn

from land_of_stories.config import Config
from land_of_stories.data import ResumableBatchSampler
from land_of_stories.tokenizer.char_tokenizer import CharTokenizer
from land_of_stories.models.transformer import BibleGenerator


@dataclass()
class TrainingState:
    completed_epochs: int = 0
    global_step: int = 0
    completed_batches_in_epoch: int = 0
    best_val_loss: float = float("inf")


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    state: TrainingState,
    config: Config,
    char_tokenizer: CharTokenizer,
) -> None:
    checkpoint = {
        "config": config.model_dump(mode="json"),
        "vocab": char_tokenizer.itos,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "completed_epochs": state.completed_epochs,
        "global_step": state.global_step,
        "python_rng": random.getstate(),
        "numpy_rng": numpy.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "completed_batches_in_epoch": state.completed_batches_in_epoch,
        "best_val_loss": state.best_val_loss
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(checkpoint, tmp)
    os.replace(tmp, path)


def load_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    state: TrainingState,
    resumable_sampler: ResumableBatchSampler
) -> None:

    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint_dict = torch.load(path, map_location="cpu", weights_only=False)

    model.load_state_dict(checkpoint_dict["model"])
    scheduler.load_state_dict(checkpoint_dict["scheduler"])
    optimizer.load_state_dict(checkpoint_dict["optimizer"])

    state.completed_epochs = checkpoint_dict["completed_epochs"]
    state.global_step = checkpoint_dict["global_step"]
    state.completed_batches_in_epoch = checkpoint_dict["completed_batches_in_epoch"]
    state.best_val_loss = checkpoint_dict["best_val_loss"]

    random.setstate(checkpoint_dict["python_rng"])
    numpy.random.set_state(checkpoint_dict["numpy_rng"])
    torch.set_rng_state(checkpoint_dict["torch_rng"])

    resumable_sampler.load_state_dict({
        "epoch": state.completed_epochs,
        "completed_batches": state.completed_batches_in_epoch,
        "seed": checkpoint_dict["config"]["training"]["seed"],
    })


def load_model_for_inference(path: Path, device: torch.device) -> tuple[nn.Module, list[str]]:
    checkpoint_dict = torch.load(path, map_location="cpu", weights_only=False)
    model_cfg = checkpoint_dict["config"]["model"]
    vocab = checkpoint_dict["vocab"]
    model = BibleGenerator(model_cfg["num_layers"], model_cfg["embedding_dim"], len(vocab), model_cfg["max_sequence_length"], model_cfg["num_heads"])
    model.load_state_dict(checkpoint_dict["model"])
    return model.to(device), vocab
