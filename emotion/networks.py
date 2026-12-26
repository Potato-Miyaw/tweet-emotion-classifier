"""The two neural networks that are trained from scratch."""

import torch
from torch import nn


class FeedForwardNetwork(nn.Module):
    """TF-IDF scores in, one score per emotion out."""

    def __init__(self, input_size, num_classes, hidden1=256, hidden2=128, dropout=0.5):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, hidden1),
            nn.BatchNorm1d(hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.BatchNorm1d(hidden2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden2, num_classes),
        )

    def forward(self, features):
        return self.layers(features)


class LSTMNetwork(nn.Module):
    """Reads the words in both directions and classifies the final states."""

    def __init__(self, vocab_size, num_classes, embedding_dim=128, hidden_dim=256,
                 num_layers=2, dropout=0.5):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, word_ids, lengths):
        # Packing tells the LSTM to stop at the real end of each tweet, not at the padding.
        packed = nn.utils.rnn.pack_padded_sequence(
            self.embedding(word_ids), lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, (hidden, _) = self.lstm(packed)
        # The last two states are the top layer's forward and backward directions.
        both_directions = torch.cat((hidden[-2], hidden[-1]), dim=1)
        return self.output(self.dropout(both_directions))
