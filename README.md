# Tweet emotion classifier

[![Tests](https://github.com/Potato-Miyaw/tweet-emotion-classifier/actions/workflows/tests.yml/badge.svg)](https://github.com/Potato-Miyaw/tweet-emotion-classifier/actions/workflows/tests.yml)

This project reads a short English tweet and predicts one of six emotions: anger, fear, joy, love, sadness or surprise. It compares five models, from a simple word-count baseline to two fine-tuned transformers.

The best test result is 93.40% accuracy and 0.8970 macro F1, from a RoBERTa model that was already trained on tweets.

I first did this as a course project at EPITA. This repository is a later version, where I rebuilt the code as a small package and fixed how the models were chosen and tested. [What changed](#what-changed-since-the-course-version) covers the differences.

## Results

| Model | Dev accuracy | Dev macro F1 | Test accuracy | Test macro F1 |
| --- | ---: | ---: | ---: | ---: |
| TF-IDF + logistic regression | 84.35% | 0.7545 | 84.05% | 0.7498 |
| TF-IDF network | 85.27% | 0.8114 | 83.40% | 0.7846 |
| Bidirectional LSTM | 91.26% | 0.8819 | 91.35% | 0.8670 |
| DistilBERT | 94.23% | 0.9116 | 92.85% | 0.8804 |
| Twitter RoBERTa | 93.47% | 0.8993 | 93.40% | 0.8970 |

Accuracy is the share of tweets labelled correctly. Macro F1 gives every emotion the same weight, so a model can't score well just by getting joy and sadness right, which make up almost two thirds of the test tweets.

DistilBERT was the best model on the development split, so it is the one I would have picked before looking at the test set. RoBERTa then did slightly better on test. The gap between them is 11 tweets out of 2,000, from one training run each, so I wouldn't call either one the clear winner.

F1 for each emotion on the test set:

| Test F1 | anger | fear | joy | love | sadness | surprise |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TF-IDF + logistic regression | 0.8110 | 0.8067 | 0.8722 | 0.6295 | 0.8958 | 0.4835 |
| TF-IDF network | 0.7852 | 0.7962 | 0.8780 | 0.6989 | 0.8774 | 0.6716 |
| Bidirectional LSTM | 0.9071 | 0.8950 | 0.9291 | 0.7940 | 0.9604 | 0.7167 |
| DistilBERT | 0.9317 | 0.8705 | 0.9527 | 0.8393 | 0.9706 | 0.7176 |
| Twitter RoBERTa | 0.9297 | 0.8934 | 0.9572 | 0.8476 | 0.9655 | 0.7883 |

![Confusion matrices for the five models on the test set](results/confusion_matrices.png)

All of these numbers come from the files in [`results/`](results/), which the scripts write.

## The models

| Name in the commands | Model |
|---|---|
| `logistic` | Logistic regression on TF-IDF features (weighted counts of words). Added in this version as a baseline, it was not in the course project |
| `tfidf_network` | Feed-forward network with two hidden layers on TF-IDF features |
| `lstm` | Two-layer bidirectional LSTM that learns its own word vectors |
| `distilbert` | [distilbert-base-uncased](https://huggingface.co/distilbert/distilbert-base-uncased), fine-tuned |
| `roberta` | [twitter-roberta-base-emotion](https://huggingface.co/cardiffnlp/twitter-roberta-base-emotion), fine-tuned. It was made for four emotions, so its last layer is replaced with one for six |

## How each split was used

The dataset comes as 16,000 training tweets and 2,000 test tweets.

Before splitting, I removed from the training file:

- 11 texts that are also in the test file
- 30 texts that appear with two different labels, as there is no way to tell which one is right
- 1 repeated copy

The 15,928 tweets left are split 85/15, with the same mix of emotions in both parts and a fixed seed:

| Split | Tweets | Used for |
|---|---:|---|
| Train | 13,538 | Fitting the models |
| Development | 2,390 | Choosing the best epoch and when to stop, by macro F1 |
| Test | 2,000 | Scoring each finished model once |

The test texts are also used in one other place, to find and remove the 11 copies above. `evaluate` refuses to score a model again if its test result is already saved.

This test set is not completely fresh, though. The course version used it to choose the best epoch, so I had already seen scores on it before starting this version. I kept many of the settings from the course project, so some of that may carry over.

## What the models get wrong

Joy and love are the hardest pair. Of RoBERTa's 132 mistakes on the test set, 48 are between these two. Fear and surprise come next with 25.

Surprise has the lowest F1 for all five models, and it is also the rarest emotion, with 479 training tweets against 4,541 for joy. The logistic baseline finds only 22 of the 66 surprise tweets and half of the love tweets, and it calls most of the missed love tweets joy.

I also tried DistilBERT on three made-up sentences:

| Text | Prediction |
|---|---|
| i feel so lucky to have you in my life | joy (99.9%) |
| i am not happy about this at all | joy (91.3%) |
| the meeting starts at three | anger (42.9%) |

The second one is plainly wrong, and the model is very confident about it. The third has no emotion at all, but the model has no "none" option and must pick one.

## Limits

- The labels came from hashtags that people put in their own tweets, not from someone reading each tweet, so some of them are wrong. The 30 texts with two labels are an example of this.
- Each model was trained once with one seed. Another seed would give slightly different scores.
- Both transformers had their best epoch at the limit of four, so training for longer might have helped. I kept the limit, as I had already fixed the settings.
- The data is lowercase English without punctuation. Other languages, longer texts and text from other places have not been tested.
- The percentages from `predict` are not a reliable measure of how sure you should be, as the example above shows.
- It is a learning project. It should not be used to judge a person's mood or mental health.

## Run it

You need Python 3.12. From the main folder:

```
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux or macOS
pip install -r requirements.txt
```

For an NVIDIA GPU, install the CUDA build of PyTorch first. The command is at the top of [`requirements.txt`](requirements.txt).

The dataset and the trained models are not included. [`data/README.md`](data/README.md) explains how to get the data. After that, train a model and try it:

```
python -m emotion.train --model logistic --results-dir my_results
python -m emotion.evaluate --model logistic --results-dir my_results
python -m emotion.predict --model logistic "i feel so lucky to have you"
```

`--results-dir my_results` keeps your scores apart from mine. The names for `--model` are in the table above. The logistic baseline takes a few seconds. On my GTX 1650, the TF-IDF network took about 30 seconds and the LSTM about 3 minutes.

If training stops halfway, run the same command again and it continues from the last finished epoch.

### Training the transformers on Google Colab

RoBERTa was too slow on my 4 GB GPU, so I trained both transformers on a free Tesla T4, which took about 1.5 minutes for DistilBERT and 3 minutes for RoBERTa.

1. Run `python notebooks/make_colab_zip.py` to make `colab_upload.zip`.
2. Open [`notebooks/train_transformers_colab.ipynb`](notebooks/train_transformers_colab.ipynb) in Colab and choose a T4 GPU.
3. Run all the cells and pick the zip when asked.
4. Unpack the downloaded `colab_results.zip` in the main folder.

The notebook uses the same `emotion` package and checks that the split is identical before training. It only shows development scores. The test scoring was done afterwards on my computer.

### Tests

```
python -m pytest
```

There are 25 tests, for the cleaning, the split, saving and loading each kind of model, and the commands. They use small made-up data and don't download anything. GitHub Actions also runs them on each push.

## What changed since the course version

| Model | Course version, test accuracy | This version, test accuracy |
|---|---:|---:|
| TF-IDF network | 85.85% | 83.40% |
| LSTM | 92.10% | 91.35% |
| RoBERTa | 93.20% | 93.40% |

In the course version, I used the test set both to choose the best epoch and to report the final score. This tends to make scores look better than they are. Now the choice is made on the development split. The two columns can't be compared directly, as this version also trains on fewer tweets, removes the repeated ones and trains RoBERTa for four epochs instead of two.

DistilBERT and the logistic baseline have no course score to compare with here.

Each model is now saved together with its own preprocessing and settings, so it can be loaded with one call, and the notebook code is split into files with tests.

## Files

```
emotion/      data cleaning, models, training, scoring and the commands
notebooks/    the Colab notebook and the script that packs the upload
results/      saved scores, summary table and figure
tests/        fast tests on made-up data
data/         put the dataset here (see data/README.md)
```

## Data and credits

The dataset is [dair-ai/emotion](https://huggingface.co/datasets/dair-ai/emotion), from [CARER: Contextualized Affect Representations for Emotion Recognition](https://aclanthology.org/D18-1404/) (Saravia et al., EMNLP 2018). Its authors ask that it is used for educational and research purposes only, so it is not included here, and neither are the models trained on it.

DistilBERT is released under Apache 2.0. I could not find a licence on the page of the Twitter RoBERTa model, so please check with its authors before using it for anything beyond study.

## Use of AI

The original course project is my own work. For this version, I used Claude to refactor the code to follow better practices, write the tests and draft this README. I trained the transformers myself on Google Colab.

## Licence

My code is under the [MIT licence](LICENSE). This covers the code only. The dataset and the pretrained models keep their own terms, described above.

Made by Syed Rayan Alam Nasser.
