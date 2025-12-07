from collections import OrderedDict
from itertools import pairwise
from typing import Dict, Iterable, List, Optional, Self, Set

import pandas as pd
import torch
from icu import Collator, Locale
from sklearn.base import BaseEstimator, TransformerMixin
from torchtyping import TensorType


class ArabicEmbeddingVectorizer(BaseEstimator, TransformerMixin):
    """a character-level vectorizer for Arabic text. Produces a concatenated
    vector of character embeddings for an input word."""

    def __init__(self, locale: str, alphabet: List[str], device: str) -> None:
        self._collator = Collator.createInstance(Locale(locale))

        # TODO replace with char_vectorizer.control_tokens.index(" ")
        self._eos_char = " "  # space is a control token for <eos> or </s>
        self.vocabulary_: List[str] = [self._eos_char] + alphabet

        self._device = device

        # default pseudo-vector to track char counts.
        self._initial_char_counts: Dict[str, int] = dict.fromkeys(
            sorted(list(self.vocabulary_)), 0
        )  # TODO self.vocabulary_ should be sorted already?
        # TODO remove control tokens from the initial char counts?

        # instance variables not set at init time.
        # self._embedding_file = f"data/arabic_char_embedding_{locale}.parquet"
        self._embedding_matrix: Optional[pd.DataFrame] = None

    def __repr__(self) -> str:
        return f"ArabicEmbeddingVectorizer(embedding shape={self._embedding_matrix.shape if self._embedding_matrix is not None else None})"

    def __str__(self) -> str:
        return f"ArabicEmbeddingVectorizer(embedding shape={self._embedding_matrix.shape if self._embedding_matrix is not None else None})"

    @property
    def embedding(self) -> pd.DataFrame | None:
        """Expose embedding matrix to external code."""
        return self._embedding_matrix

    def fit(self, X: Iterable[str], y=None) -> Self:
        """Generate a embedding matrix for the vocabulary based on the corpus'
        cleaned word list. Words should have no diacritics/punctuation/etc.

        Each row corresponds to a character in the vocabulary.
        """

        # If the parquet file already exists, skip filtering.
        # TODO WAIT, wouldn't this embedding change on each shuffle of the data?
        # try:
        # self._embedding_matrix = pd.read_parquet(self._embedding_file)
        # print("Parquet file found. Loaded embedding matrix from disk.\n")
        # except FileNotFoundError:
        # print("Parquet file not found. Creating embedding matrix...\n")

        accumulator: OrderedDict[str, Dict[str, int]] = OrderedDict()

        # fill a dict of dicts with co-occurrence counts
        for word in X:
            # pairwise is ~ a k=2 window
            for a, b in pairwise(word + self._eos_char):
                if a not in accumulator:
                    accumulator[a] = self._initial_char_counts.copy()
                    # copy(), else we get the same dict for each because of C references.

                accumulator[a][b] += 1

        # Make the dataframe all nice and neat by sorting the keys alphabetically using the collator.
        accumulator = OrderedDict(
            sorted(accumulator.items(), key=lambda x: self._collator.getSortKey(x[0]))
        )
        # Later, we can do more advanced stuff like sort columns by frequency of access?
        #  = a micro-optimization at this scale.

        # TODO remove control tokens from the accumulator?

        # make it a dataframe for easier querying and serializing later
        df = pd.DataFrame(accumulator)

        # create normal distributions
        row_sums: pd.Series = df.sum(axis=1)
        embedding_matrix = df.div(row_sums, axis=0).fillna(0)

        # embedding_matrix.to_parquet(self._embedding_file)
        self._embedding_matrix = embedding_matrix

        # except Exception as e:
        # print("Cannot continue. Error loading the embedding matrix:", e)
        # raise e

        return self

    def transform(
        self,
        text: str,
        padding: bool = True,
        max_len: int = 20,  # only optional when padding is False
    ) -> TensorType[torch.float32]:
        """Transform a single word into concatenated character embeddings then pad it."""

        if self._embedding_matrix is None:
            raise ValueError("The vectorizer has not been fitted yet.")

        word_len = len(text)
        if padding and word_len > max_len:
            word_len = max_len

        representation = self._embedding_matrix[list(text)].values.flatten()
        representation = (
            torch.from_numpy(representation).to(torch.float32).to(self._device)
        )

        # TODO could use torch.nn.utils.rnn.pad_sequence() and possibly in the batching step instead?
        padding_tensor = torch.full(
            (1, self._embedding_matrix.shape[0]), 0, dtype=torch.float32
        ).to(self._device)

        #  if max_len - word_len == 0, this will error out.
        if max_len - word_len > 0:
            padding = (
                torch.cat([padding_tensor] * (max_len - word_len), dim=0)
                .flatten()
                .to(self._device)
            )
        else:
            padding = torch.tensor([], dtype=torch.float32).to(self._device)

        return torch.cat((representation, padding)).flatten()
