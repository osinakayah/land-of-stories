import time
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.data import DataLoader

from land_of_stories.checkpoint import TrainingState


@dataclass(frozen=True)
class StepMetrics:
    loss: float
    learning_rate: float
    grad_norm: float
    step_time: float
    global_step: int


def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    criterion: nn.Module,
    state: TrainingState,
    device: torch.device,
    on_save_checkpoint: Callable[[TrainingState], None],
    checkpoint_every: int,
    on_step: Callable[[StepMetrics], None] | None = None,
    on_eval: Callable[[TrainingState], None] | None = None,
    eval_every: int = 400,
) -> float:
    model.train()
    total_loss = 0.0
    counts = 0
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)


        start = time.perf_counter()
        optimizer.zero_grad()
        output = model(x)

        b, seq, vocab_size = output.shape
        loss = criterion(output.reshape(-1, vocab_size), y.reshape(-1))
        loss.backward()

        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        grad_norm = nn.utils.get_total_norm(gradients)
        grad_norm_value = grad_norm.item()

        optimizer.step()
        scheduler.step()
        state.global_step += 1
        state.completed_batches_in_epoch += 1
        step_time = time.perf_counter() - start

        if on_eval is not None and state.global_step % eval_every == 0:
            on_eval(state)
            model.train()


        if state.global_step % checkpoint_every == 0:
            on_save_checkpoint(state)
        if on_step is not None:
            current_lr = optimizer.param_groups[0]["lr"]
            metrics = StepMetrics(
                loss=loss.item(),
                learning_rate=current_lr,
                grad_norm=grad_norm_value,
                step_time=step_time,
                global_step=state.global_step,
            )
            on_step(metrics)

        total_loss += loss.item() * x.size(0)
        counts += x.size(0)
    if counts == 0:
        raise ValueError("Train dataloader must have at least one sample")
    return total_loss / counts


def validate_one_epoch(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    counts = 0
    with torch.inference_mode():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            output = model(x)
            b, seq, vocab_size = output.shape
            loss = criterion(output.reshape(-1, vocab_size), y.reshape(-1))
            total_loss += loss.item() * x.size(0)
            counts += x.size(0)

    if counts == 0:
        raise ValueError("Validation dataloader must have at least one sample")
    return total_loss / counts
