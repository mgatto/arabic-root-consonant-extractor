# from typing import Literal
# from sklearn.feature_extraction import DictVectorizer

import pandas as pd
import torch
from icu import Collator, Locale
from torch.utils.data import Dataset
from torchtyping import TensorType

from ArabicCharVectorizer import ArabicCharVectorizer


class MushafDataset(Dataset):
    def __init__(self, data: pd.DataFrame, locale) -> None:
        self._collator = Collator.createInstance(Locale(locale))
        self._data: pd.DataFrame = data
        self._max_word_len: int = self._data["normalized"].str.len().max()

        # print(f"MushafDataset: Max word length in dataset: {self._max_word_len}")

        self._vectorizer = ArabicCharVectorizer(locale)
        self._vectorizer.fit(self._data["normalized"])

        # pseudo-vectorizer for the actual roots, i.e. the labels.
        # freeze the mapping by sorting it else we could get different models on separete runs of the same data
        sorted_roots = sorted(
            self._data["root"].apply(lambda x: "".join(x)).unique(),
            key=self._collator.getSortKey,
        )
        # TODO Or, dict(enumerate(sorted_roots))
        self.label_to_idx = {root: idx for idx, root in enumerate(sorted_roots)}
        self.idx_to_label = {idx: root for root, idx in self.label_to_idx.items()}

        # self.locale: str = locale
        # self.words: pd.Series = data["normalized"]
        # self.word_vectors = self._vectorizer.fit(data["normalized"])
        # self.labels: pd.Series = data["root"]

    @property
    def labels(self):
        """Expose unique labels to external code."""
        return sorted(self.label_to_idx.keys())
        # TODO make it an instance variable to avoid sorting each time?

    @property
    def vectorizer(self):
        """Expose vectorizer itself to external code mostly to get char indices"""
        return self._vectorizer

    def __len__(self):
        return len(self._data["root"])  # number of labels

    def __getitem__(self, idx: int):
        current_row: pd.Series = self._data.iloc[idx]
        # print(
        # f"MushafDataset: using instance var word length in dataset: {self._max_word_len}"
        # )

        # vectorizer pads the samples to max_word_len
        sample: TensorType[torch.float32] = self._vectorizer.transform(
            current_row["normalized"], padding=True, max_len=self._max_word_len
        )
        # TODO could get the labels from the vectorizer and call it the vectorizer's vocab.
        label: TensorType[torch.float32] = torch.tensor(
            [self.label_to_idx["".join(current_row["root"])]],
            dtype=torch.float32,  # supposed to be "long" for CrossEntropyLoss
        )

        # TODO tensorize it here instead of in ArabicCharVectorizer?
        return sample, label  # , current_row["normalized"], current_row["root"]
