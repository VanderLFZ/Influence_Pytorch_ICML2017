import numpy as np
import torch
from torch.utils.data import Dataset


class DataSet:
    def __init__(self, x, labels):
        if len(x.shape) > 2:
            x = np.reshape(x, [x.shape[0], -1])

        assert x.shape[0] == labels.shape[0]

        x = x.astype(np.float32)
        labels = labels.astype(np.int64)

        self._x = x
        self._labels = labels
        self._num_examples = x.shape[0]

    @property
    def x(self):
        return self._x

    @property
    def labels(self):
        return self._labels

    @property
    def num_examples(self):
        return self._num_examples


class DataSets:
    def __init__(self, train, validation, test):
        self.train = train
        self.validation = validation
        self.test = test


class TorchDataset(Dataset):

    # PyTorch Dataset wrapper
    def __init__(self, x, labels):
        self.x = torch.from_numpy(x).float()
        self.labels = torch.from_numpy(labels).long()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.x[idx], self.labels[idx]
