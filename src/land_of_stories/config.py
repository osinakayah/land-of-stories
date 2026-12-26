from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class DataConfig(BaseModel):
    raw_path: Path
    processed_dataset: Path
    processed_train_dataset: Path
    processed_val_dataset: Path
    train_ratio: float
    sequence_length: int
    tokenizer_type: str
    train_stride: int = Field(default=1, gt=0)
    val_stride: int = Field(default=1, gt=0)


class ModelConfig(BaseModel):
    embedding_dim: int
    num_layers: int
    max_sequence_length: int
    num_heads: int
    dropout: float = Field(default=0.0, ge=0, lt=1)


class TrainingConfig(BaseModel):
    epoch: int
    batch_size: int
    learning_rate: float
    checkpoint_dir: Path
    seed: int
    device: Literal["auto", "cpu", "cuda", "mps"] = "auto"
    debug: bool = False
    checkpoint_every: int = Field(default=1000, gt=0)
    warmup_ratio: float
    min_lr: float
    eval_every: int = Field(default=400, gt=0)
    grad_clip: float = Field(default=1.0, gt=0)


class Config(BaseModel):
    data: DataConfig
    model: ModelConfig
    training: TrainingConfig


def load_config(path: str | Path) -> Config:
    with open(path) as f:
        data = yaml.safe_load(f)

    return Config.model_validate(data)
