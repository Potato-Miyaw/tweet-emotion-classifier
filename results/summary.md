| Model | Dev accuracy | Dev macro F1 | Test accuracy | Test macro F1 |
| --- | ---: | ---: | ---: | ---: |
| TF-IDF + logistic regression | 84.35% | 0.7545 | 84.05% | 0.7498 |
| TF-IDF network | 85.27% | 0.8114 | 83.40% | 0.7846 |
| Bidirectional LSTM | 91.26% | 0.8819 | 91.35% | 0.8670 |
| DistilBERT | 94.23% | 0.9116 | 92.85% | 0.8804 |
| Twitter RoBERTa | 93.47% | 0.8993 | 93.40% | 0.8970 |

| Test F1 | anger | fear | joy | love | sadness | surprise |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TF-IDF + logistic regression | 0.8110 | 0.8067 | 0.8722 | 0.6295 | 0.8958 | 0.4835 |
| TF-IDF network | 0.7852 | 0.7962 | 0.8780 | 0.6989 | 0.8774 | 0.6716 |
| Bidirectional LSTM | 0.9071 | 0.8950 | 0.9291 | 0.7940 | 0.9604 | 0.7167 |
| DistilBERT | 0.9317 | 0.8705 | 0.9527 | 0.8393 | 0.9706 | 0.7176 |
| Twitter RoBERTa | 0.9297 | 0.8934 | 0.9572 | 0.8476 | 0.9655 | 0.7883 |
