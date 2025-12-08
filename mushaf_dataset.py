import pandas as pd
import torch
from icu import Collator, Locale
from torch.utils.data import Dataset
from torchtyping import TensorType

from arabic_char_vectorizer import ArabicCharVectorizer


class MushafDataset(Dataset):
    """Dataset for the al-Mus'haf dataset."""

    def __init__(self, data: pd.DataFrame, locale) -> None:
        """
        Initialize the MushafDataset.

        Args:
            data (pd.DataFrame): The dataframe containing the data.
            locale (str): The locale to use for the dataset.
        """
        self._collator = Collator.createInstance(Locale(locale))
        self._data: pd.DataFrame = data
        self._max_word_len: int = self._data["normalized"].str.len().max()

        self._device = torch.get_default_device()

        self._char_vectorizer = ArabicCharVectorizer(locale)
        # needs to be the column of words instead of root, in order to make a complete alphabet.
        self._char_vectorizer.fit(
            self._data["normalized"]
        )  # vocabulary_ is now available

        # pseudo-vectorizer for the actual roots, i.e. the labels.
        # freeze the mapping by sorting it else we could get different models on separete runs of the same data
        sorted_roots = sorted(
            self._data["root"].apply(lambda x: "".join(x)).unique(),
            key=self._collator.getSortKey,
        )

        self._label_to_idx = {root: idx for idx, root in enumerate(sorted_roots)}
        self._idx_to_label = {idx: root for root, idx in self._label_to_idx.items()}
        # TODO Or, dict(enumerate(sorted_roots))

    @property
    def labels(self):
        """Expose unique labels to external code."""
        return sorted(self._label_to_idx.keys())
        # TODO make it an instance variable to avoid sorting each time?

    @property
    def char_vectorizer(self):
        """Expose char vectorizer itself to external code mostly to get char indices"""
        return self._char_vectorizer

    @property
    def max_len(self) -> int:
        """Expose maximum word length in the dataset."""
        return self._max_word_len

    @property
    def label_to_idx(self):
        """Expose label to index mapping."""
        return self._label_to_idx

    @property
    def idx_to_label(self):
        """Expose index to label mapping."""
        return self._idx_to_label

    def __len__(self):
        return len(self._data["root"])  # number of labels

    def __getitem__(self, idx: int):
        current_row: pd.Series = self._data.iloc[idx]

        # Get character indices for the word
        char_indices = self._char_vectorizer.transform(
            current_row["normalized"], one_hot=False
        )

        # Pad or truncate to max_word_len
        # Get <pad> token index from vocabulary
        pad_idx = self._char_vectorizer.vocabulary_.index("<pad>")
        if len(char_indices) < self._max_word_len:
            # Pad with <pad> token
            char_indices = char_indices + [pad_idx] * (
                self._max_word_len - len(char_indices)
            )
        else:
            # Truncate to max_word_len
            char_indices = char_indices[: self._max_word_len]

        # Convert to tensor (LongTensor for indices)
        sample: TensorType[torch.long] = torch.tensor(char_indices, dtype=torch.long)

        # Label: one-hot encoded root
        # Root is stored as a list, so join it to a string before transforming
        root_str = "".join(current_row["root"])
        label: TensorType[torch.float32] = torch.tensor(
            self._char_vectorizer.transform(root_str, one_hot=True),
            dtype=torch.float32,
        )
        # it doesn't like torch.long AKA int64 (on MPS device)?

        return sample, label
