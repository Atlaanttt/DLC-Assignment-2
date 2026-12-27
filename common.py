"""The notebooks and predict.py use the same encoders and models."""
import random
import re

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


def set_seed():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)


def parse_events(text):
    # Both "[E5,E22,E5]" and "E5 E22 E5" are valid.
    events = re.findall(r'E\d+', text)
    if not events or re.sub(r"""E\d+|[\s,'"\[\]]""", '', text):
        raise ValueError('Expected event IDs such as E5 E22 E5')
    return events


def encode(rows, vocab, length):
    # A row can be a URL string or a list of HDFS event IDs.
    x = np.zeros((len(rows), length), dtype=np.int64)
    for i, row in enumerate(rows):
        ids = [vocab.get(token, 1) for token in row[:length]]
        x[i, :len(ids)] = ids
    return torch.from_numpy(x)


class URLCNN(nn.Module):
    def __init__(self, vocab_size, kernel_size=5):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 32, padding_idx=0)
        self.conv = nn.Conv1d(32, 128, kernel_size)
        self.dropout = nn.Dropout(0.3)
        self.output = nn.Linear(128, 1)

    def forward(self, x):
        x = self.embedding(x).transpose(1, 2)
        x = torch.relu(self.conv(x))
        x = x.amax(dim=2)  # strongest match for each filter
        return self.output(self.dropout(x)).squeeze(1)


class LogGRU(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 16, padding_idx=0)
        self.gru = nn.GRU(16, 64, batch_first=True)
        self.output = nn.Linear(64, 1)

    def forward(self, x):
        lengths = (x != 0).sum(dim=1)
        packed = pack_padded_sequence(self.embedding(x), lengths.cpu(),
                                      batch_first=True, enforce_sorted=False)
        _, last = self.gru(packed)
        return self.output(last[-1]).squeeze(1)


@torch.no_grad()
def score(model, x):
    model.eval()
    batches = [torch.sigmoid(model(batch)) for batch in x.split(1024)]
    return torch.cat(batches).numpy()
