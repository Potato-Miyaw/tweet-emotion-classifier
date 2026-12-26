"""One class per model. Each owns its preprocessing, its settings and its weights.

Every classifier has the same methods, so the scripts treat them all alike:
    fit_preprocessing(texts)   learn the vocabulary or TF-IDF weights and build the model
    predict_proba(texts)       one row of six probabilities per text
    save(folder) / load        one folder holds everything the model needs
"""

import json
import re
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .data import LABELS, SEED
from .networks import FeedForwardNetwork, LSTMNetwork


class Classifier:
    """What all models share: settings, saving and turning scores into labels."""

    kind = None
    default_settings = {}

    def __init__(self, name, **settings):
        self.name = name
        self.settings = {**self.default_settings, **settings}

    def predict(self, texts):
        return [LABELS[i] for i in self.predict_proba(texts).argmax(axis=1)]

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self._save_parts(folder)
        info = {"kind": self.kind, "name": self.name, "labels": LABELS, "settings": self.settings}
        (folder / "settings.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


class LogisticBaseline(Classifier):
    """TF-IDF features and logistic regression: the score a neural model should beat."""

    kind = "logistic"
    default_settings = {"max_features": 5000, "max_iter": 1000}

    def fit(self, texts, labels):
        self.vectorizer = TfidfVectorizer(
            max_features=self.settings["max_features"], ngram_range=(1, 2))
        self.model = LogisticRegression(max_iter=self.settings["max_iter"], random_state=SEED)
        self.model.fit(self.vectorizer.fit_transform(texts), [LABELS.index(l) for l in labels])

    def predict_proba(self, texts):
        found = self.model.predict_proba(self.vectorizer.transform(texts))
        # Put each column in its LABELS position, even if a label was absent from training.
        probabilities = np.zeros((len(texts), len(LABELS)))
        probabilities[:, self.model.classes_] = found
        return probabilities

    def _save_parts(self, folder):
        joblib.dump({"vectorizer": self.vectorizer, "model": self.model}, folder / "model.joblib")

    def _load_parts(self, folder):
        parts = joblib.load(folder / "model.joblib")
        self.vectorizer, self.model = parts["vectorizer"], parts["model"]


class NeuralClassifier(Classifier):
    """Shared by the three PyTorch models. Training itself is in training.py."""

    def __init__(self, name, **settings):
        super().__init__(name, **settings)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.network = None

    @property
    def use_mixed_precision(self):
        return False

    def logits(self, batch):
        """Raw scores for one batch made by collate()."""
        batch = {name: values.to(self.device) for name, values in batch.items()}
        return self.network(**batch)

    def predict_proba(self, texts, batch_size=64):
        self.network.eval()
        examples = self.encode(texts)
        results = []
        with torch.no_grad():
            for start in range(0, len(examples), batch_size):
                scores = self.logits(self.collate(examples[start:start + batch_size]))
                results.append(torch.softmax(scores.float(), dim=1).cpu().numpy())
        return np.concatenate(results) if results else np.zeros((0, len(LABELS)))

    def _save_parts(self, folder):
        self._save_preprocessing(folder)
        torch.save(self.network.state_dict(), folder / "weights.pt")

    def _load_parts(self, folder):
        self._load_preprocessing(folder)
        self._build_network()
        weights = torch.load(folder / "weights.pt", map_location=self.device, weights_only=True)
        self.network.load_state_dict(weights)


class TfidfNetworkClassifier(NeuralClassifier):
    kind = "tfidf_network"
    default_settings = {
        "max_features": 5000, "hidden1": 256, "hidden2": 128, "dropout": 0.5,
        "epochs": 20, "patience": 3, "batch_size": 32, "learning_rate": 1e-3,
        "weight_decay": 1e-5,
    }

    def fit_preprocessing(self, texts):
        self.vectorizer = TfidfVectorizer(
            max_features=self.settings["max_features"], ngram_range=(1, 2))
        self.vectorizer.fit(texts)
        self._build_network()

    def _build_network(self):
        s = self.settings
        self.network = FeedForwardNetwork(
            len(self.vectorizer.vocabulary_), len(LABELS), s["hidden1"], s["hidden2"], s["dropout"]
        ).to(self.device)

    def encode(self, texts):
        return self.vectorizer.transform(texts).toarray().astype(np.float32)

    def collate(self, examples):
        return {"features": torch.from_numpy(np.stack(examples))}

    def _save_preprocessing(self, folder):
        joblib.dump(self.vectorizer, folder / "vectorizer.joblib")

    def _load_preprocessing(self, folder):
        self.vectorizer = joblib.load(folder / "vectorizer.joblib")


PAD, UNKNOWN = 0, 1


def tokenize(text):
    """Lowercase the text and split it into words."""
    return re.findall(r"\b\w+\b", text.lower())


def build_vocabulary(texts, size):
    """Number the most common words. 0 is padding and 1 is any unknown word."""
    counts = Counter(word for text in texts for word in tokenize(text))
    words = [word for word, _ in counts.most_common(size - 2)]
    return {"<PAD>": PAD, "<UNK>": UNKNOWN,
            **{word: number for number, word in enumerate(words, start=2)}}


class LSTMClassifier(NeuralClassifier):
    kind = "lstm"
    default_settings = {
        "vocab_size": 10000, "embedding_dim": 128, "hidden_dim": 256, "num_layers": 2,
        "dropout": 0.5, "epochs": 20, "patience": 3, "batch_size": 32,
        "learning_rate": 1e-3, "weight_decay": 1e-5, "clip_norm": 5.0,
    }

    def fit_preprocessing(self, texts):
        self.vocabulary = build_vocabulary(texts, self.settings["vocab_size"])
        self._build_network()

    def _build_network(self):
        s = self.settings
        self.network = LSTMNetwork(
            len(self.vocabulary), len(LABELS), s["embedding_dim"], s["hidden_dim"],
            s["num_layers"], s["dropout"]
        ).to(self.device)

    def encode(self, texts):
        # An empty text becomes one unknown word, because an LSTM needs at least one step.
        return [[self.vocabulary.get(word, UNKNOWN) for word in tokenize(text)] or [UNKNOWN]
                for text in texts]

    def collate(self, examples):
        return {
            "word_ids": pad_sequence([torch.tensor(e) for e in examples],
                                     batch_first=True, padding_value=PAD),
            "lengths": torch.tensor([len(e) for e in examples]),
        }

    def _save_preprocessing(self, folder):
        (folder / "vocabulary.json").write_text(
            json.dumps(self.vocabulary, ensure_ascii=False), encoding="utf-8")

    def _load_preprocessing(self, folder):
        self.vocabulary = json.loads((folder / "vocabulary.json").read_text(encoding="utf-8"))


class TransformerClassifier(NeuralClassifier):
    """A pretrained transformer with a new six-emotion output layer, fine-tuned end to end."""

    kind = "transformer"
    default_settings = {
        "pretrained": None, "max_length": 128, "epochs": 4, "patience": 2, "batch_size": 32,
        "part_size": 8, "learning_rate": 5e-5, "weight_decay": 0.01,
        "warmup_steps": 200, "clip_norm": 1.0,
    }

    @property
    def use_mixed_precision(self):
        return self.device.type == "cuda"

    def fit_preprocessing(self, texts):
        # Nothing to learn from our texts: the tokenizer comes with the pretrained model.
        source = self.settings["pretrained"]
        self.tokenizer = AutoTokenizer.from_pretrained(source)
        self.network = AutoModelForSequenceClassification.from_pretrained(
            source, num_labels=len(LABELS), ignore_mismatched_sizes=True,
            id2label=dict(enumerate(LABELS)),
            label2id={label: number for number, label in enumerate(LABELS)},
        ).to(self.device)

    def encode(self, texts):
        if not texts:
            return []
        return self.tokenizer(list(texts), truncation=True,
                              max_length=self.settings["max_length"])["input_ids"]

    def collate(self, examples):
        # Pad only to the longest tweet in the batch, which is much faster than always 128.
        padded = self.tokenizer.pad({"input_ids": examples}, return_tensors="pt")
        return {"input_ids": padded["input_ids"], "attention_mask": padded["attention_mask"]}

    def logits(self, batch):
        batch = {name: values.to(self.device) for name, values in batch.items()}
        return self.network(**batch).logits

    def _save_parts(self, folder):
        self.tokenizer.save_pretrained(folder)
        self.network.save_pretrained(folder)

    def _load_parts(self, folder):
        self.tokenizer = AutoTokenizer.from_pretrained(folder)
        self.network = AutoModelForSequenceClassification.from_pretrained(folder).to(self.device)


KINDS = {c.kind: c for c in
         (LogisticBaseline, TfidfNetworkClassifier, LSTMClassifier, TransformerClassifier)}

# The names used on the command line.
MODELS = {
    "logistic": lambda: LogisticBaseline("logistic"),
    "tfidf_network": lambda: TfidfNetworkClassifier("tfidf_network"),
    "lstm": lambda: LSTMClassifier("lstm"),
    "distilbert": lambda: TransformerClassifier("distilbert", pretrained="distilbert-base-uncased"),
    "roberta": lambda: TransformerClassifier(
        "roberta", pretrained="cardiffnlp/twitter-roberta-base-emotion"),
}


def load_classifier(folder):
    """Load any saved model, together with the preprocessing it was trained with.

    Only open model folders you trust: .joblib files can run code when loaded.
    """
    folder = Path(folder)
    if not (folder / "settings.json").exists():
        raise SystemExit(f"No trained model in {folder}. Run: python -m emotion.train")
    info = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
    if info["labels"] != LABELS:
        raise ValueError("This model was trained with a different list of emotions.")
    classifier = KINDS[info["kind"]](info["name"], **info["settings"])
    classifier._load_parts(folder)
    return classifier
