"""Run the commands the way a user would, on tiny data."""

import json

import pytest

from emotion import evaluate, predict, report, train


@pytest.fixture
def folders(tmp_path, data_dir):
    return ["--models-dir", str(tmp_path / "models")], [
        "--data-dir", str(data_dir), "--results-dir", str(tmp_path / "results")]


@pytest.mark.parametrize("model", ["logistic", "tfidf_network"])
def test_train_evaluate_predict_report(tmp_path, folders, capsys, model):
    models, rest = folders
    train.main(["--model", model, *models, *rest])
    evaluate.main(["--model", model, *models, *rest])

    result = json.loads((tmp_path / "results/test" / f"{model}.json").read_text())
    assert result["examples"] == 6
    assert sum(map(sum, result["confusion_matrix"])) == 6

    with pytest.raises(SystemExit, match="one test run"):
        evaluate.main(["--model", model, *models, *rest])
    with pytest.raises(SystemExit, match="already holds"):
        train.main(["--model", model, *models, *rest])

    capsys.readouterr()
    predict.main(["--model", model, *models, "i feel happy", "i feel scared"])
    assert capsys.readouterr().out.count("%") == 6

    report.main(["--results-dir", str(tmp_path / "results")])
    assert (tmp_path / "results/confusion_matrices.png").exists()


def test_missing_data_gives_a_clear_message(tmp_path):
    with pytest.raises(SystemExit, match="Missing"):
        train.main(["--model", "logistic", "--data-dir", str(tmp_path),
                    "--models-dir", str(tmp_path / "models")])
