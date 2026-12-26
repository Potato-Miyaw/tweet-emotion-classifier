"""Train one model. The test file is only used to remove its texts from the training data.

Example: python -m emotion.train --model lstm
"""

import argparse
import json
import platform
import time
from pathlib import Path

import sklearn
import torch
import transformers

from .classifiers import MODELS, load_classifier
from .data import SEED, load_splits
from .metrics import score
from .training import train_network


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--epochs", type=int, help="maximum number of epochs")
    parser.add_argument("--part-size", type=int, help="tweets on the GPU at once "
                        "(transformers); lower it if you run out of memory")
    args = parser.parse_args(argv)

    folder = Path(args.models_dir) / args.model
    if (folder / "settings.json").exists() and not (folder / "checkpoint.pt").exists():
        raise SystemExit(f"{folder} already holds a trained model. Delete it to train again.")

    splits, counts = load_splits(args.data_dir)
    print("Data:", counts)
    classifier = MODELS[args.model]()
    if args.epochs:
        classifier.settings["epochs"] = args.epochs
    if args.part_size and "part_size" in classifier.settings:
        classifier.settings["part_size"] = args.part_size

    started = time.time()
    if args.model == "logistic":
        texts, labels = zip(*splits["train"])
        classifier.fit(texts, labels)
        classifier.save(folder)
        history = []
        seconds = time.time() - started
    else:
        history = train_network(classifier, splits["train"], splits["dev"], folder)
        seconds = sum(epoch["seconds"] for epoch in history)

    # Score the saved files, not the model in memory, so the result is what users will load.
    dev_texts, dev_labels = zip(*splits["dev"])
    dev = score(dev_labels, load_classifier(folder).predict(dev_texts))
    print(f"Development: accuracy {dev['accuracy']:.4f}, macro F1 {dev['macro_f1']:.4f}")

    report = {
        "model": args.model,
        "seed": SEED,
        "data": counts,
        "settings": classifier.settings,
        "history": history,
        "training_seconds": round(seconds, 1),
        "development": dev,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "scikit_learn": sklearn.__version__,
            "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        },
    }
    output = Path(args.results_dir) / "development" / f"{args.model}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Saved", output)


if __name__ == "__main__":
    main()
