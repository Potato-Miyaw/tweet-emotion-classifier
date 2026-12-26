from collections import Counter

import pytest

from emotion.data import clean_train, fingerprint, load_file, load_splits, split_train_dev


def test_load_file_reads_text_and_label(tmp_path):
    path = tmp_path / "tweets.txt"
    path.write_text("i feel great;joy\n\ni am so; so tired;sadness\n", encoding="utf-8")
    assert load_file(path) == [("i feel great", "joy"), ("i am so; so tired", "sadness")]


@pytest.mark.parametrize("line", ["no label here", "i feel fine;boredom"])
def test_load_file_rejects_bad_lines(tmp_path, line):
    path = tmp_path / "tweets.txt"
    path.write_text(line, encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        load_file(path)


def test_clean_train_removes_leaks_conflicts_and_copies():
    train = [("in test", "joy"), ("unclear", "joy"), ("unclear", "love"),
             ("twice", "fear"), ("twice", "fear"), ("fine", "anger")]
    cleaned, counts = clean_train(train, [("in test", "sadness")])
    assert cleaned == [("twice", "fear"), ("fine", "anger")]
    assert counts == {"rows_in_file": 6, "texts_also_in_test": 1,
                      "texts_with_conflicting_labels": 1, "extra_copies_removed": 1,
                      "rows_kept": 2}


def test_split_is_repeatable_and_keeps_the_label_mix(rows):
    train, dev = split_train_dev(rows)
    assert (train, dev) == tuple(split_train_dev(rows))
    assert len(train) == 102 and len(dev) == 18
    assert set(Counter(label for _, label in dev).values()) == {3}


def test_no_text_is_in_two_splits(data_dir):
    # Add a repeated text and one that is also in the test file.
    with open(data_dir / "train.txt", "a", encoding="utf-8") as file:
        file.write("i feel happy today number 0;joy\nnow i am happy;joy\n")
    splits, _ = load_splits(data_dir)
    texts = {name: {text for text, _ in part} for name, part in splits.items()}
    assert not texts["train"] & texts["dev"]
    assert not texts["train"] & texts["test"]
    assert not texts["dev"] & texts["test"]
    assert len(texts["train"]) + len(texts["dev"]) == 120


def test_fingerprint_notices_any_change(rows):
    assert fingerprint(rows) == fingerprint(list(rows))
    assert fingerprint(rows) != fingerprint(rows[::-1])
    assert fingerprint(rows) != fingerprint(rows[1:])
