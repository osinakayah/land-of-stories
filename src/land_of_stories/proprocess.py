from pathlib import Path

from land_of_stories.config import Config


def read_text_file(path):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    return text


def _save_text_file(path: Path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def start_preprocess(config: Config):
    raw_dir: Path = config.data.raw_path
    whole_text = ""
    for s in sorted(raw_dir.glob("*.txt")):
        txt_content = read_text_file(s).splitlines()[1:]  # Remove title in first line
        cleaned_txt_content = [
            ":".join(line.split(":")[2:]).strip() for line in txt_content
        ]
        whole_text = whole_text + "\n".join(cleaned_txt_content) + "\n"

    config.data.processed_dataset.parent.mkdir(parents=True, exist_ok=True)
    _save_text_file(config.data.processed_dataset, whole_text)
    saved_bible = whole_text.splitlines()

    lines_for_training = int(config.data.train_ratio * len(saved_bible))

    _save_text_file(
        config.data.processed_train_dataset, "\n".join(saved_bible[:lines_for_training])
    )
    _save_text_file(
        config.data.processed_val_dataset, "\n".join(saved_bible[lines_for_training:])
    )
