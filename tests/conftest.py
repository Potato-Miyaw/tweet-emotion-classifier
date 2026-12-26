import pytest

from emotion.data import LABELS

# One telling word per emotion, so tiny models have something to learn.
WORDS = {"anger": "furious", "fear": "scared", "joy": "happy",
         "love": "adored", "sadness": "gloomy", "surprise": "amazed"}


@pytest.fixture
def rows():
    return [(f"i feel {WORDS[label]} today number {i}", label)
            for i in range(20) for label in LABELS]


@pytest.fixture
def data_dir(tmp_path, rows):
    folder = tmp_path / "data"
    folder.mkdir()
    test_rows = [(f"now i am {WORDS[label]}", label) for label in LABELS]
    for name, part in (("train", rows), ("test", test_rows)):
        lines = "".join(f"{text};{label}\n" for text, label in part)
        (folder / f"{name}.txt").write_text(lines, encoding="utf-8")
    return folder


@pytest.fixture
def tiny_transformer(tmp_path):
    """A very small untrained BERT, so the tests never download a model."""
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizer

    folder = tmp_path / "tiny_bert"
    folder.mkdir()
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "i", "feel", "today", *WORDS.values()]
    vocabulary = {word: number for number, word in enumerate(words)}
    BertTokenizer(vocab=vocabulary).save_pretrained(folder)
    config = BertConfig(vocab_size=len(words), hidden_size=16, num_hidden_layers=1,
                        num_attention_heads=2, intermediate_size=32, num_labels=4)
    BertForSequenceClassification(config).save_pretrained(folder)
    return str(folder)
