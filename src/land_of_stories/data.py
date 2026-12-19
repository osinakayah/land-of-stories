from collections.abc import Generator
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset, Sampler, Subset, random_split


def split_dataset(
    dataset: Dataset, train_fraction: float, seed: int
) -> tuple[Subset[Any], Subset[Any]]:
    """

    :param dataset: The whole dataset
    :param train_fraction: The fraction of the dataset to use for training (between 0 and 1)
    :param seed: The random seed
    :return: Subset[tuple[Tensor, ...]]
    """

    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1")
    generator = torch.Generator().manual_seed(seed)
    val_fraction = 1 - train_fraction
    train_subset, val_subset = random_split(
        dataset, [train_fraction, val_fraction], generator=generator
    )
    if len(train_subset) == 0 or len(val_subset) == 0:
        raise ValueError("Split produces an empty subset")
    return train_subset, val_subset


def build_dataloaders(
    train_dataset: Dataset, val_dataset: Dataset, batch_size: int, seed: int
) -> tuple[DataLoader[Any], DataLoader[Any]]:
    train_generator = torch.Generator().manual_seed(seed)
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=train_generator,
    )
    val_dataloader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=0
    )
    return train_dataloader, val_dataloader


class CharDataset(Dataset):
    """Next-character windows over a 1-D tensor of token ids.

    Window ``i`` starts at ``i * stride``. ``stride=1`` gives every possible
    window (heavily overlapping); ``stride=seq_len`` gives non-overlapping ones.
    """

    def __init__(self, token_ids: torch.Tensor, seq_len: int, stride: int = 1):
        super().__init__()
        if seq_len <= 0:
            raise ValueError("seq_len must be positive")
        if stride <= 0:
            raise ValueError("stride must be positive")
        if len(token_ids) <= seq_len:
            raise ValueError(
                f"Need more than seq_len={seq_len} tokens, got {len(token_ids)}"
            )
        self.token_ids = token_ids
        self.seq_len = seq_len
        self.stride = stride

    def __len__(self):
        # Last valid start s satisfies s + seq_len + 1 <= len(token_ids)
        return (len(self.token_ids) - self.seq_len - 1) // self.stride + 1

    def __getitem__(self, index):
        start = index * self.stride
        x = self.token_ids[start : start + self.seq_len]
        y = self.token_ids[start + 1 : start + 1 + self.seq_len]
        return x.long(), y.long()


class ResumableBatchSampler(Sampler[list[int]]):
    def __init__(
        self, permutation: list[int], batch_size: int, completed_batches: int = 0
    ) -> None:
        self.permutation = permutation
        self.batch_size = batch_size
        self.completed_batches = completed_batches

    def __iter__(self) -> Generator[list[int], None, None]:
        starting_position = self.completed_batches * self.batch_size

        for start in range(starting_position, len(self.permutation), self.batch_size):
            yield self.permutation[start : start + self.batch_size]
