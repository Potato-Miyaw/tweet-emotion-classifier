# Data

The dataset is not included in this repository. Put two files in this folder:

| File | Rows | Format |
|---|---:|---|
| `train.txt` | 16,000 | `text;label` |
| `test.txt` | 2,000 | `text;label` |

One line looks like `i feel great today;joy`. The labels are anger, fear, joy, love, sadness and surprise.

I received these files with my course. The same dataset, with the same number of training and test rows, is published by its authors as [dair-ai/emotion](https://huggingface.co/datasets/dair-ai/emotion). To write it in this format, run this from the main folder after `pip install datasets`:

```python
from datasets import load_dataset

data = load_dataset("dair-ai/emotion", "split")
names = data["train"].features["label"].names
for part in ("train", "test"):
    with open(f"data/{part}.txt", "w", encoding="utf-8") as file:
        for row in data[part]:
            file.write(f"{row['text']};{names[row['label']]}\n")
```

I have not run this snippet or compared the public copy with my files line by line, so your scores may differ slightly from mine.

The authors ask that the dataset is used for educational and research purposes only, and that their paper is cited: [CARER: Contextualized Affect Representations for Emotion Recognition](https://aclanthology.org/D18-1404/) (Saravia et al., 2018).
