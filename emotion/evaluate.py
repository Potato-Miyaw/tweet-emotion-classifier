"""Score a trained model once on the test set.

Example: python -m emotion.evaluate --model lstm
"""

import argparse
import json
from pathlib import Path

from .classifiers import MODELS, load_classifier
from .data import load_splits
from .metrics import score


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args(argv)

    # Scoring again and again on test is how a test set stops being a fair check.
    output = Path(args.results_dir) / "test" / f"{args.model}.json"
    if output.exists():
        raise SystemExit(
            f"{output} already exists: this model has had its one test run.\n"
            "To check your own trained model, use another --results-dir.")
    folder = Path(args.models_dir) / args.model
    if (folder / "checkpoint.pt").exists():
        raise SystemExit(f"{folder} has not finished training.")

    splits, _ = load_splits(args.data_dir)
    texts, labels = zip(*splits["test"])
    result = {"model": args.model, **score(labels, load_classifier(folder).predict(texts))}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Test: accuracy {result['accuracy']:.4f}, macro F1 {result['macro_f1']:.4f}")
    print("Saved", output)


if __name__ == "__main__":
    main()
