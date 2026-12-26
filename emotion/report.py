"""Turn the saved result files into the README tables and the confusion matrix figure.

Example: python -m emotion.report
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to a file, no window needed
import matplotlib.pyplot as plt

from .data import LABELS

NAMES = {
    "logistic": "TF-IDF + logistic regression",
    "tfidf_network": "TF-IDF network",
    "lstm": "Bidirectional LSTM",
    "distilbert": "DistilBERT",
    "roberta": "Twitter RoBERTa",
}


def table(header, rows):
    lines = [header, ["---"] + ["---:"] * (len(header) - 1)] + rows
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def draw_confusion_matrices(results, path):
    """One small heatmap per model. Colour is the share of each true emotion (each row)."""
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.6), layout="constrained")
    for axis, (name, result) in zip(axes.flat, results.items()):
        for row, values in enumerate(result["confusion_matrix"]):
            total = sum(values) or 1
            for column, value in enumerate(values):
                share = value / total
                axis.add_patch(plt.Rectangle(
                    (column - 0.5, row - 0.5), 1, 1, color=plt.cm.Blues(share)))
                axis.text(column, row, value, ha="center", va="center",
                          color="white" if share > 0.55 else "#222222")
        axis.set(xlim=(-0.5, 5.5), ylim=(5.5, -0.5), title=NAMES[name], aspect="equal",
                 xlabel="Predicted", ylabel="True")
        axis.set_xticks(range(6), LABELS, rotation=45, ha="right")
        axis.set_yticks(range(6), LABELS)
    for axis in axes.flat[len(results):]:
        axis.axis("off")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default="results")
    folder = Path(parser.parse_args(argv).results_dir)

    def read(split):
        return {name: json.loads((folder / split / f"{name}.json").read_text(encoding="utf-8"))
                for name in NAMES if (folder / split / f"{name}.json").exists()}

    development, test = read("development"), read("test")
    if not test:
        raise SystemExit("No test results yet. Run: python -m emotion.evaluate")

    scores = table(
        ["Model", "Dev accuracy", "Dev macro F1", "Test accuracy", "Test macro F1"],
        [[NAMES[n],
          f"{development[n]['development']['accuracy']:.2%}",
          f"{development[n]['development']['macro_f1']:.4f}",
          f"{r['accuracy']:.2%}", f"{r['macro_f1']:.4f}"] for n, r in test.items()])
    emotions = table(
        ["Test F1"] + LABELS,
        [[NAMES[n]] + [f"{r['f1_per_emotion'][label]:.4f}" for label in LABELS]
         for n, r in test.items()])
    (folder / "summary.md").write_text(scores + "\n\n" + emotions + "\n", encoding="utf-8")
    draw_confusion_matrices(test, folder / "confusion_matrices.png")
    print(scores + "\n\n" + emotions)


if __name__ == "__main__":
    main()
