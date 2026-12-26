from typing import Any, Generator, Dict

import torch
from torch import Tensor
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
    train_dataset: Dataset, val_dataset: Dataset, train_sampler: Sampler, val_sampler: Sampler, seed: int
) -> tuple[DataLoader[Any], DataLoader[Any]]:
    generator = torch.Generator().manual_seed(seed)
    train_dataloader = DataLoader(
        train_dataset,
        sampler=train_sampler,
        num_workers=0,
        batch_size=None,
        generator=generator,
    )
    val_dataloader = DataLoader(
        val_dataset, sampler=val_sampler, num_workers=0, shuffle=False, batch_size=None,
        generator=generator,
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
        start = start.unsqueeze(1)
        start = start + torch.arange(self.seq_len)
        x = self.token_ids[start]
        y = self.token_ids[start + 1]
        return x.long(), y.long()


class ResumableBatchSampler(Sampler[Tensor]):
    def __init__(
        self, dataset: Dataset, batch_size: int, seed: int = 0
    ) -> None:
        self.dataset = dataset
        self.batch_size = batch_size
        self.seed = seed

        self.epoch = 0
        self.completed_batches = 0

    def __iter__(self) -> Generator[Tensor, None, None]:
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        permutation = torch.randperm(len(self.dataset), generator=generator)

        starting_position = self.completed_batches * self.batch_size

        for start in range(starting_position, len(permutation), self.batch_size):
            yield permutation[start : start + self.batch_size]

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        self.epoch = state_dict["epoch"]
        self.completed_batches = state_dict["completed_batches"]
        self.seed = state_dict["seed"]

    def next_epoch(self) -> None:
        self.epoch += 1
        self.completed_batches = 0

