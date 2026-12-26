import math

import torch
from torch import nn

from land_of_stories.checkpoint import TrainingState
from land_of_stories.engine import train_one_epoch
from land_of_stories.models.transformer import BibleGenerator

VOCAB, B, S = 64, 4, 16
STEPS, LR = 100, 3e-3


def test_model_overfits_single_batch():
    torch.manual_seed(0)
    model = BibleGenerator(2, 64, VOCAB, S, 4, dropout=0.0)
    seq = torch.randint(0, VOCAB, (B, S + 1))
    x, y = seq[:, :-1], seq[:, 1:]
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    state = TrainingState()
    losses = []

    # train_one_epoch only iterates its loader, so the same batch repeated stands in for a DataLoader.
    train_one_epoch(
        model,
        [(x, y)] * STEPS,
        optimizer,
        scheduler,
        nn.CrossEntropyLoss(),
        state,
        torch.device("cpu"),
        on_save_checkpoint=lambda s: None,
        checkpoint_every=STEPS + 1,
        on_step=lambda metrics: losses.append(metrics.loss),
    )

    assert state.global_step == STEPS
    assert abs(losses[0] - math.log(VOCAB)) < 0.3
    assert losses[-1] < 0.05
