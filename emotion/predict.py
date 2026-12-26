"""Predict the emotion of one or more texts.

Example: python -m emotion.predict --model lstm "i feel so lucky to have you"
"""

import argparse
from pathlib import Path

from .classifiers import MODELS, load_classifier
from .data import LABELS


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("texts", nargs="+")
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--models-dir", default="models")
    args = parser.parse_args(argv)

    classifier = load_classifier(Path(args.models_dir) / args.model)
    for text, probabilities in zip(args.texts, classifier.predict_proba(args.texts)):
        print(text)
        for number in probabilities.argsort()[::-1][:3]:
            print(f"  {LABELS[number]:<9} {probabilities[number]:.1%}")


if __name__ == "__main__":
    main()
