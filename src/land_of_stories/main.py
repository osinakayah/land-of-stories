import logging
from pathlib import Path

import typer

from land_of_stories.config import Config, load_config
from land_of_stories.proprocess import start_preprocess
from land_of_stories.train import perform_training
from land_of_stories.inference import start_inference

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
app = typer.Typer()



@app.command()
def preprocess(config_path: str):
    config: Config = load_config(config_path)
    start_preprocess(config)


@app.command()
def train(config_path: str, resume: bool):
    config: Config = load_config(config_path)
    perform_training(config, resume)


@app.command()
def run_inference(
    checkpoint: Path = Path("checkpoints/best.pt"),
    prompt: str = "In the beginning",
    max_new_tokens: int = 300,
    temperature: float = 0.8,
    top_k: int | None = 20,
    seed: int = 0,
    device: str = "auto",
):
    start_inference(checkpoint, prompt, max_new_tokens, temperature, top_k, seed, device)


def main():
    app()
