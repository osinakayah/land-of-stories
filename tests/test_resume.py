import math

import pytest

from land_of_stories import train
from land_of_stories.config import Config
from land_of_stories.data import CharDataset

TEXT = (
    "In the beginning God created the heaven and the earth. "
    "And the earth was without form, and void; and darkness was upon the face of the deep. "
)
SEQ_LEN, STRIDE, BATCH, EPOCHS = 16, 16, 4, 2
DROPOUT = 0.2


class Crash(Exception):
    pass


def make_config(tmp_path, checkpoint_dir, checkpoint_every):
    train_text, val_text = TEXT * 3, TEXT
    for name, text in [("all", train_text + val_text), ("train", train_text), ("val", val_text)]:
        (tmp_path / f"{name}.txt").write_text(text)
    return Config.model_validate(
        {
            "data": {
                "raw_path": str(tmp_path),
                "processed_dataset": str(tmp_path / "all.txt"),
                "processed_train_dataset": str(tmp_path / "train.txt"),
                "processed_val_dataset": str(tmp_path / "val.txt"),
                "train_ratio": 0.8,
                "sequence_length": SEQ_LEN,
                "tokenizer_type": "character",
                "train_stride": STRIDE,
                "val_stride": STRIDE,
            },
            "model": {
                "embedding_dim": 32,
                "num_layers": 2,
                "max_sequence_length": SEQ_LEN,
                "num_heads": 4,
                "dropout": DROPOUT,
            },
            "training": {
                "epoch": EPOCHS,
                "batch_size": BATCH,
                "learning_rate": 0.001,
                "checkpoint_dir": str(checkpoint_dir),
                "seed": 0,
                "device": "cpu",
                "eval_every": 2,
                "checkpoint_every": checkpoint_every,
                "warmup_ratio": 0.2,
                "min_lr": 0.0001,
            },
        }
    )


def steps_per_epoch() -> int:
    train_tokens = len(TEXT * 3)
    windows = len(CharDataset(range(train_tokens), SEQ_LEN, STRIDE))
    return math.ceil(windows / BATCH)


def record_losses(monkeypatch, crash_at=None):
    losses = {}

    def on_step(metrics):
        losses[metrics.global_step] = metrics.loss
        if metrics.global_step == crash_at:
            raise Crash

    monkeypatch.setattr(train, "log_step_all", on_step)
    return losses


@pytest.mark.parametrize("where", ["mid_epoch", "end_of_epoch"])
def test_resume_matches_uninterrupted_run(tmp_path, monkeypatch, where):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    per_epoch = steps_per_epoch()
    total = per_epoch * EPOCHS
    k = per_epoch // 2 if where == "mid_epoch" else per_epoch

    expected = record_losses(monkeypatch)
    train.perform_training(make_config(tmp_path, tmp_path / "straight", total), resume=False)
    assert sorted(expected) == list(range(1, total + 1))

    config = make_config(tmp_path, tmp_path / "resumed", k)
    record_losses(monkeypatch, crash_at=k)
    with pytest.raises(Crash):
        train.perform_training(config, resume=False)

    resumed = record_losses(monkeypatch)
    train.perform_training(config, resume=True)

    assert sorted(resumed) == list(range(k + 1, total + 1))
    assert resumed == {step: expected[step] for step in resumed}
