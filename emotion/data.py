"""Load the tweets, remove repeats and make the train/development split.

Run `python -m emotion.data` to see the split sizes and a fingerprint of each part.
"""

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

from sklearn.model_selection import train_test_split

LABELS = ["anger", "fear", "joy", "love", "sadness", "surprise"]
SEED = 42
DEV_SIZE = 0.15


def load_file(path):
    """Read a `text;label` file and return a list of (text, label) pairs."""
    rows = []
    with open(path, encoding="utf-8") as file:
        for number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            text, separator, label = line.rpartition(";")
            if not separator or label not in LABELS:
                raise ValueError(f"{Path(path).name}, line {number}: expected 'text;label'")
            rows.append((text.strip(), label))
    return rows


def clean_train(train_rows, test_rows):
    """Drop training texts that could leak or that contradict themselves.

    1. Texts that also occur in the test file are removed.
    2. Texts listed with two different labels are removed: we can't tell which is right.
    3. Texts repeated with the same label are kept once.

    Returns the cleaned rows and a dictionary counting what was removed.
    """
    test_texts = {text for text, _ in test_rows}
    labels_by_text = defaultdict(list)
    for text, label in train_rows:
        labels_by_text[text].append(label)

    cleaned = []
    counts = {
        "rows_in_file": len(train_rows),
        "texts_also_in_test": 0,
        "texts_with_conflicting_labels": 0,
        "extra_copies_removed": 0,
    }
    for text, labels in labels_by_text.items():
        if text in test_texts:
            counts["texts_also_in_test"] += 1
        elif len(set(labels)) > 1:
            counts["texts_with_conflicting_labels"] += 1
        else:
            counts["extra_copies_removed"] += len(labels) - 1
            cleaned.append((text, labels[0]))
    counts["rows_kept"] = len(cleaned)
    return cleaned, counts


def split_train_dev(rows, dev_size=DEV_SIZE, seed=SEED):
    """Split into train and development parts with the same mix of emotions."""
    labels = [label for _, label in rows]
    return train_test_split(rows, test_size=dev_size, random_state=seed, stratify=labels)


def load_splits(data_dir):
    """Return {"train", "dev", "test"} rows and the cleaning counts."""
    data_dir = Path(data_dir)
    for name in ("train.txt", "test.txt"):
        if not (data_dir / name).exists():
            raise SystemExit(f"Missing {data_dir / name}. See data/README.md.")
    test = load_file(data_dir / "test.txt")
    cleaned, counts = clean_train(load_file(data_dir / "train.txt"), test)
    train, dev = split_train_dev(cleaned)
    counts.update(train=len(train), dev=len(dev), test=len(test))
    return {"train": train, "dev": dev, "test": test}, counts


def fingerprint(rows):
    """A short code that changes if any text, label or position changes."""
    joined = "\n".join(f"{text};{label}" for text, label in rows)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:12]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    for part, part_rows in load_splits(parser.parse_args().data_dir)[0].items():
        print(part, len(part_rows), fingerprint(part_rows))
