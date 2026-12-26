import json

import numpy as np
import pytest
import torch

from emotion import classifiers
from emotion.classifiers import (
    LogisticBaseline, LSTMClassifier, TfidfNetworkClassifier, TransformerClassifier,
    build_vocabulary, load_classifier, tokenize,
)
from emotion.data import LABELS, split_train_dev
from emotion.networks import FeedForwardNetwork, LSTMNetwork
from emotion.training import train_network

TEXTS = ["i feel happy", "", "words never seen before"]


@pytest.fixture(params=["tfidf_network", "lstm", "transformer"])
def neural(request, tiny_transformer):
    """Each neural model in turn, small enough to train in a moment."""
    if request.param == "tfidf_network":
        return TfidfNetworkClassifier("tiny", hidden1=16, hidden2=8, epochs=3)
    if request.param == "lstm":
        return LSTMClassifier("tiny", embedding_dim=8, hidden_dim=8, epochs=3)
    return TransformerClassifier("tiny", pretrained=tiny_transformer, epochs=3, max_length=16)


def test_tokenize_and_vocabulary():
    assert tokenize("I'm SO happy!") == ["i", "m", "so", "happy"]
    vocabulary = build_vocabulary(["a a b", "a b c"], size=4)
    assert vocabulary == {"<PAD>": 0, "<UNK>": 1, "a": 2, "b": 3}


def test_network_output_shapes():
    assert FeedForwardNetwork(50, 6)(torch.rand(4, 50)).shape == (4, 6)
    word_ids = torch.tensor([[2, 3, 4], [5, 0, 0]])
    assert LSTMNetwork(10, 6)(word_ids, torch.tensor([3, 1])).shape == (2, 6)


def test_lstm_ignores_padding():
    network = LSTMNetwork(10, 6).eval()
    short = network(torch.tensor([[2, 3]]), torch.tensor([2]))
    padded = network(torch.tensor([[2, 3, 0, 0]]), torch.tensor([2]))
    assert torch.allclose(short, padded, atol=1e-6)


def test_logistic_baseline_learns_and_reloads(tmp_path, rows):
    baseline = LogisticBaseline("logistic")
    baseline.fit(*zip(*rows))
    baseline.save(tmp_path / "model")
    loaded = load_classifier(tmp_path / "model")
    assert loaded.predict(["furious", "gloomy"]) == ["anger", "sadness"]
    np.testing.assert_allclose(loaded.predict_proba(TEXTS), baseline.predict_proba(TEXTS))


def test_neural_model_save_and_load_round_trip(tmp_path, rows, neural):
    neural.fit_preprocessing([text for text, _ in rows])
    before = neural.predict_proba(TEXTS)
    neural.save(tmp_path / "model")
    after = load_classifier(tmp_path / "model").predict_proba(TEXTS)
    assert before.shape == (3, len(LABELS))
    np.testing.assert_allclose(before.sum(axis=1), 1, atol=1e-5)
    np.testing.assert_allclose(before, after, atol=1e-5)


def test_training_saves_the_best_epoch(tmp_path, rows, neural):
    train, dev = split_train_dev(rows)
    history = train_network(neural, train, dev, tmp_path / "model")
    assert 1 <= len(history) <= 3
    assert not (tmp_path / "model" / "checkpoint.pt").exists()
    texts, labels = zip(*dev)
    predicted = load_classifier(tmp_path / "model").predict(texts)
    accuracy = np.mean([p == l for p, l in zip(predicted, labels)])
    best = max(history, key=lambda h: h["dev_macro_f1"])
    assert accuracy == pytest.approx(best["dev_accuracy"], abs=1e-4)


def test_interrupted_training_gives_the_same_result(tmp_path, rows, monkeypatch):
    """Stop after one epoch, run again, and compare with an uninterrupted run."""
    from emotion import training

    train, dev = split_train_dev(rows)

    def new_model():
        return LSTMClassifier("tiny", embedding_dim=8, hidden_dim=8, epochs=3)

    full = train_network(new_model(), train, dev, tmp_path / "full")
    real_epoch = training.train_one_epoch

    def stop_in_second_epoch(*args):
        if args[-1] == 2:
            raise KeyboardInterrupt
        return real_epoch(*args)

    monkeypatch.setattr(training, "train_one_epoch", stop_in_second_epoch)
    with pytest.raises(KeyboardInterrupt):
        train_network(new_model(), train, dev, tmp_path / "stopped")
    monkeypatch.setattr(training, "train_one_epoch", real_epoch)
    resumed = train_network(new_model(), train, dev, tmp_path / "stopped")

    assert len(resumed) == len(full)
    for a, b in zip(resumed, full):
        assert a["train_loss"] == pytest.approx(b["train_loss"], abs=1e-3)


def test_split_batches_give_the_same_gradients_as_whole_ones(tiny_transformer, rows):
    from emotion.training import make_optimizer, train_one_epoch

    losses, gradients = [], []
    texts, labels = zip(*rows[:32])
    targets = torch.tensor([LABELS.index(label) for label in labels])
    for part_size in (32, 8):
        torch.manual_seed(0)
        model = TransformerClassifier("tiny", pretrained=tiny_transformer, part_size=part_size)
        model.device = torch.device("cpu")  # exact arithmetic, so the two can be compared
        model.fit_preprocessing(texts)
        for module in model.network.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0.0
        optimizer, _ = make_optimizer(model, 10)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        # One batch of 32, so the gradients are still there afterwards.
        losses.append(train_one_epoch(
            model, model.encode(texts), targets, optimizer, scheduler, scaler, 1))
        gradients.append(torch.cat([p.grad.flatten() for p in model.network.parameters()]))
    assert losses[0] == pytest.approx(losses[1], abs=1e-5)
    assert torch.allclose(gradients[0], gradients[1], atol=1e-5)


def test_loading_a_model_with_other_labels_fails(tmp_path, rows):
    baseline = LogisticBaseline("logistic")
    baseline.fit(*zip(*rows))
    baseline.save(tmp_path)
    path = tmp_path / "settings.json"
    info = json.loads(path.read_text(encoding="utf-8"))
    info["labels"] = info["labels"][::-1]
    path.write_text(json.dumps(info), encoding="utf-8")
    with pytest.raises(ValueError, match="different list"):
        load_classifier(tmp_path)


def test_every_command_line_model_has_a_loader():
    for name, make in classifiers.MODELS.items():
        model = make()
        assert model.name == name and model.kind in classifiers.KINDS


def test_resume_allows_a_new_part_size_but_not_other_settings(
        tmp_path, rows, tiny_transformer, monkeypatch):
    from emotion import training

    train, dev = split_train_dev(rows)
    real_epoch = training.train_one_epoch

    def stop_in_second_epoch(*args):
        if args[-1] == 2:
            raise KeyboardInterrupt
        return real_epoch(*args)

    def run(**settings):
        model = TransformerClassifier("tiny", pretrained=tiny_transformer, epochs=2, **settings)
        return train_network(model, train, dev, tmp_path / "model")

    monkeypatch.setattr(training, "train_one_epoch", stop_in_second_epoch)
    with pytest.raises(KeyboardInterrupt):
        run(part_size=8)
    monkeypatch.setattr(training, "train_one_epoch", real_epoch)
    with pytest.raises(SystemExit, match="other settings"):
        run(part_size=8, learning_rate=1e-3)
    assert len(run(part_size=4)) == 2
