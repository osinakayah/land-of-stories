import logging
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import mlflow

from land_of_stories.config import Config
from land_of_stories.engine import StepMetrics

logger = logging.getLogger(__name__)


def log_val(step: int, val_loss: float) -> None:
    try:
        mlflow.log_metric("val_loss", val_loss, step=step)
    except mlflow.exceptions.MlflowException:
        logger.warning(
            "MLflow val logging failed at step %d",
            step,
            exc_info=True,
        )


def log_epoch(epoch, train_loss, val_loss):
    try:
        mlflow.log_metric("epoch_train_loss", train_loss, step=epoch)
        mlflow.log_metric("epoch_val_loss", val_loss, step=epoch)
    except mlflow.exceptions.MlflowException:
        logger.warning(
            "MLflow logging failed at epoch %d",
            epoch,
            exc_info=True,
        )


def log_step(metrics: StepMetrics) -> None:
    logger.info(
        "step=%d loss=%.4f lr=%.6f grad_norm=%.4f step_time=%.4fs",
        metrics.global_step,
        metrics.loss,
        metrics.learning_rate,
        metrics.grad_norm,
        metrics.step_time,
    )


def log_step_mlflow(metrics: StepMetrics) -> None:
    mlflow.log_metric("train_loss", metrics.loss, step=metrics.global_step)
    mlflow.log_metric("learning_rate", metrics.learning_rate, step=metrics.global_step)
    mlflow.log_metric("grad_norm", metrics.grad_norm, step=metrics.global_step)
    mlflow.log_metric("step_time", metrics.step_time, step=metrics.global_step)


def log_step_all(metrics: StepMetrics) -> None:
    log_step(metrics)

    try:
        log_step_mlflow(metrics)
    except mlflow.exceptions.MlflowException:
        logger.warning(
            "MLflow logging failed at step %d",
            metrics.global_step,
            exc_info=True,
        )


def log_best_model(path: Path, val_loss: float, step: int) -> None:
    try:
        mlflow.log_metric("best_val_loss", val_loss, step=step)
        mlflow.log_artifact(str(path), artifact_path="checkpoints")
    except mlflow.exceptions.MlflowException, OSError:
        logger.warning("MLflow best model logging failed at step %d", step, exc_info=True)


@contextmanager
def tracking_run(config: Config) -> Iterator[None]:
    model, training = config.model, config.training
    run_name = f"{model.num_layers}L-{model.embedding_dim}d-lr{training.learning_rate}-{datetime.now():%m%d-%H%M}"
    mlflow.set_experiment("bible-char-lm")
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(
            {
                **config.data.model_dump(mode="json"),
                **model.model_dump(mode="json"),
                **training.model_dump(mode="json"),
            }
        )
        yield
