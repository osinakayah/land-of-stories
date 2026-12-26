import logging
import math

import torch

from land_of_stories.learning_rate import get_lr
from land_of_stories.tokenizer.char_tokenizer import CharTokenizer
from land_of_stories.checkpoint import TrainingState, save_checkpoint, load_checkpoint
from land_of_stories.config import Config, DataConfig, ModelConfig, TrainingConfig
from land_of_stories.data import CharDataset, build_dataloaders, ResumableBatchSampler
from land_of_stories.device import release_cached_memory, resolve_device
from land_of_stories.engine import (
    train_one_epoch,
    validate_one_epoch,
)
from land_of_stories.models.transformer import BibleGenerator
from land_of_stories.proprocess import read_text_file
from land_of_stories.reproducibility import seed_everything
from land_of_stories.tracking import log_epoch, log_step_all, log_best_model, tracking_run, log_val

logger = logging.getLogger(__name__)

def perform_training(config: Config, resume: bool) -> None:
    data_config: DataConfig = config.data
    model_config: ModelConfig = config.model
    train_config: TrainingConfig = config.training

    with tracking_run(config):
        seed_everything(train_config.seed)

        all_data = read_text_file(data_config.processed_dataset)

        train_data = read_text_file(data_config.processed_train_dataset)
        val_data = read_text_file(data_config.processed_val_dataset)

        char_tokenizer = CharTokenizer(all_data)

        train_token_ids = char_tokenizer.encode(train_data)

        val_token_ids = char_tokenizer.encode(val_data)

        train_dataset = CharDataset(
            train_token_ids, data_config.sequence_length, data_config.train_stride
        )
        val_dataset = CharDataset(
            val_token_ids, data_config.sequence_length, data_config.val_stride
        )
        logger.info(
            "Windows per epoch: train=%d val=%d", len(train_dataset), len(val_dataset)
        )
        train_sampler = ResumableBatchSampler(train_dataset, config.training.batch_size, train_config.seed)
        val_sampler = ResumableBatchSampler(val_dataset, config.training.batch_size, train_config.seed)
        train_loader, val_loader = build_dataloaders(
            train_dataset, val_dataset, train_sampler, val_sampler, train_config.seed
        )

        device = resolve_device(train_config.device)
        logger.info("Training on %s", device)
        model = BibleGenerator(
            model_config.num_layers,
            model_config.embedding_dim,
            char_tokenizer.vocab_size,
            model_config.max_sequence_length,
            model_config.num_heads,
            model_config.dropout,
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=train_config.learning_rate)
        total_step = math.ceil(len(train_dataset) /  train_config.batch_size) * train_config.epoch

        def lr_multiplier(step):
            lr = get_lr(
                step,
                int(train_config.warmup_ratio * total_step),
                total_step,
                train_config.learning_rate,
                train_config.min_lr
            )
            return lr / train_config.learning_rate
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_multiplier)
        criterion = torch.nn.CrossEntropyLoss()

        state = TrainingState()

        def on_save_checkpoint(state: TrainingState):
            save_checkpoint(
                config.training.checkpoint_dir / "latest.pt",
                model,
                optimizer,
                scheduler,
                state,
                config,
                char_tokenizer
            )

        def on_eval(state: TrainingState):
            release_cached_memory(device)
            val_loss = validate_one_epoch(model, val_loader, criterion, device)
            release_cached_memory(device)
            log_val(state.global_step, val_loss)
            if val_loss < state.best_val_loss:
                state.best_val_loss = val_loss
                save_checkpoint(
                    config.training.checkpoint_dir / "best.pt",
                    model,
                    optimizer,
                    scheduler,
                    state,
                    config,
                    char_tokenizer
                )
                log_best_model(config.training.checkpoint_dir / "best.pt", val_loss, state.global_step)

        epoch = train_config.epoch
        if resume:
            load_checkpoint(
                config.training.checkpoint_dir / "latest.pt",
                model,
                optimizer,
                scheduler,
                state,
                train_sampler
            )
            if state.completed_batches_in_epoch >= math.ceil(len(train_dataset) / train_config.batch_size):
                state.completed_epochs += 1
                state.completed_batches_in_epoch = 0
                train_sampler.next_epoch()
        for _ in range(state.completed_epochs, epoch):
            train_loss = train_one_epoch(
                model,
                train_loader,
                optimizer,
                scheduler,
                criterion,
                state,
                device,
                on_save_checkpoint,
                train_config.checkpoint_every,
                log_step_all,
                on_eval,
                train_config.eval_every,
                train_config.grad_clip,
            )
            release_cached_memory(device)
            val_loss = validate_one_epoch(model, val_loader, criterion, device)
            release_cached_memory(device)
            state.completed_epochs += 1
            log_epoch(state.completed_epochs, train_loss, val_loss)
            state.completed_batches_in_epoch = 0
            train_sampler.next_epoch()
            if val_loss < state.best_val_loss:
                state.best_val_loss = val_loss
                save_checkpoint(
                    config.training.checkpoint_dir / "best.pt",
                    model,
                    optimizer,
                    scheduler,
                    state,
                    config,
                    char_tokenizer
                )
                log_best_model(config.training.checkpoint_dir / "best.pt", val_loss, state.global_step)
            save_checkpoint(
                config.training.checkpoint_dir / "latest.pt",
                model,
                optimizer,
                scheduler,
                state,
                config,
                char_tokenizer
            )
