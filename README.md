# land-of-stories

A small character-level language model trained on the King James Bible. It is a
decoder-only transformer written from scratch in PyTorch, trained on Apple
Silicon (MPS), with experiments tracked in MLflow.

The goal is learning: building each part by hand (tokenizer, attention, training
loop, LR schedule, checkpointing, resume) and running careful experiments on a
single 16 GB Mac.

## Model

- **Tokenizer:** character-level, 64 symbols including `<unk>`.
- **Embeddings:** learned token embeddings plus fixed sinusoidal positional
  encodings.
- **Blocks:** post-LayerNorm transformer blocks with causal multi-head
  self-attention and a GELU feed-forward layer (4× width), with dropout on both
  residual branches.
- **Output head:** `Linear(D, 4D) → GELU → Linear(4D, vocab)`.
- **Training:** Adam, linear warmup then cosine decay to `min_lr` (stepped every
  batch), cross-entropy loss, and gradient clipping by total norm. The logged
  grad norm is the value before clipping.

The default config is 4 layers, 512 dims, 8 heads, 512-character context and
dropout 0.4.

## Project layout

```
configs/config.yaml          All settings for preprocessing, model and training
src/land_of_stories/
  main.py                    CLI: preprocess, train, run-inference
  proprocess.py              Builds processed/ from raw/
  data.py                    CharDataset and ResumableBatchSampler
  models/                    Attention, transformer block, model
  tokenizer/                 Character tokenizer and embeddings
  engine.py                  Train and validation loops
  train.py                   Wires everything together
  learning_rate.py           Warmup + cosine schedule
  checkpoint.py              Save / load checkpoints (with RNG state)
  tracking.py                MLflow logging
  inference.py               Text generation
notebooks/experiment.ipynb   Scratch experiments
```

These directories are created locally and are not tracked by git: `raw/`,
`processed/`, `checkpoints/`, `mlruns/` and `mlflow.db`.

## Setup

Requires Python 3.14 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

## Development

```bash
uv run pre-commit install   # ruff lint/format and file checks on each commit
uv run pytest               # correctness tests, CPU only, a few seconds
```

CI (GitHub Actions) runs `ruff check`, `ruff format --check` and `pytest` on every
push to `main` and on pull requests. On Linux, torch comes from the CPU-only wheel
index, so CI doesn't download CUDA.

## Data

The model uses the plaintext KJV Bible split into one file per book (the
`plaintext-bible-kjv` dataset). Put the book files in `raw/plaintext-bible-kjv/`,
named like `01-genesis.txt`. Each file has the book title on the first line, then
one verse per line in the form `1:1: In the beginning...`.

Then build the processed text:

```bash
uv run land-of-stories preprocess configs/config.yaml
```

This strips titles and verse numbers, joins all books in order into
`processed/data/bible.txt`, and splits it by line. The first 80% goes to
`train_bible.txt` and the rest to `val_bible.txt`.

The split is by position, so training covers Genesis to Mark 16:7 and
validation is almost all New Testament. Validation loss therefore partly
measures a change in style, not just generalization.

## Training

```bash
uv run land-of-stories train configs/config.yaml false
```

The last argument is `resume`. It is currently required. Pass `true` to continue
from `checkpoints/latest.pt`:

```bash
uv run land-of-stories train configs/config.yaml true
```

During training:

- **Every `eval_every` steps**, the full validation set is evaluated, and
  `checkpoints/best.pt` is saved when val loss improves. `best.pt` is also
  uploaded to the MLflow run.
- **Every `checkpoint_every` steps and at each epoch end**, `checkpoints/latest.pt`
  is saved. It holds the model, optimizer, scheduler, step counters, best val
  loss and RNG state.
- **Resume** replays the same batch order. Each epoch's shuffle comes from
  `seed + epoch`, so no permutation needs to be stored. On MPS, dropout masks are
  not restored exactly, so a resumed run is statistically equivalent but not
  bit-for-bit identical.

On a laptop, keep the machine plugged in and stop it sleeping:

```bash
caffeinate -i uv run land-of-stories train configs/config.yaml false
```

## Experiment tracking

Runs are logged to the `bible-char-lm` experiment in a local SQLite store
(`mlflow.db`, with artifacts in `mlruns/`). Run commands from the repo root.

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5002
```

Each run logs:

- **Params:** the full config.
- **Per-step metrics:** `train_loss`, `learning_rate`, `grad_norm` and
  `step_time`.
- **Validation:** `val_loss` against the global step, plus `epoch_train_loss`,
  `epoch_val_loss` and `best_val_loss`.

Commit before each run, so a result can be traced to the code that produced it.

## Generating text

```bash
uv run land-of-stories run-inference --checkpoint checkpoints/best.pt \
  --prompt "In the beginning" --max-new-tokens 300 --temperature 0.8 --top-k 20
```

## Configuration

`configs/config.yaml` is validated by Pydantic (`src/land_of_stories/config.py`).
The main settings:

| Setting | Meaning |
|---|---|
| `data.sequence_length` | Context length of each training window |
| `data.train_stride` | Distance between window starts. Each character appears in about `sequence_length / train_stride` windows per epoch, so one "epoch" is many passes over the text. |
| `data.val_stride` | Use `sequence_length` for non-overlapping validation windows |
| `model.max_sequence_length` | Size of the positional table. Must be at least `data.sequence_length`. |
| `model.dropout` | Dropout on attention and feed-forward outputs |
| `training.warmup_ratio` | Fraction of total steps used for linear warmup |
| `training.min_lr` | Final learning rate at the end of the cosine decay |
| `training.eval_every` | Steps between validations |
| `training.checkpoint_every` | Steps between `latest.pt` saves |
| `training.grad_clip` | Max total gradient norm; larger gradients are scaled down to it |

## Results so far

Best validation loss (cross-entropy per character; random guessing is
ln 64 ≈ 4.16):

| Setup | Best val loss |
|---|--------------|
| 1 layer, no dropout | 1.261        |
| 1 layer, dropout 0.2 | 1.251        |
| 2 layers, dropout 0.2 | 1.199        |
| 4 layers, dropout 0.2 | 1.154        |
| 4 layers, dropout 0.3 | 1.132        |
| 4 layers, dropout 0.4, sinusoidal positions | 1.10         |

These runs differ in some data settings (`train_stride`, `val_stride`, seed), so
treat small gaps as noise. Differences between seeds were about 0.01.

What was learned:

- More depth helped.
- The 4-layer model overfits within about one epoch, so dropout is essential.
  Without it, val loss went from 1.28 to 3.64 over three epochs.
- Sinusoidal positions learn faster early but end up about the same as learned
  positions.
