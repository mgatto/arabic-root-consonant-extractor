from functools import reduce
from typing import Dict, Iterable, List, Optional, Self, Set

from icu import Collator, Locale
from sklearn.base import BaseEstimator, TransformerMixin


class ArabicCharVectorizer(BaseEstimator, TransformerMixin):
    """a character-level vectorizer for Arabic text."""

    def __init__(self, locale: str) -> None:
        self.collator = Collator.createInstance(Locale(locale))
        self.vocabulary_: List[str] = []

        # pad=0 and unk=1, very good.
        self.control_tokens: List[str] = ["<pad>", "<unk>"]

    def __repr__(self) -> str:
        return f"ArabicCharVectorizer(vocabulary_len={len(self.vocabulary_)})"

    def __str__(self) -> str:
        return f"ArabicCharVectorizer(vocabulary_len={len(self.vocabulary_)})"

    def index_of(self, char: str) -> Optional[int]:
        """Get the index of a character in the vocabulary, or None if not found."""
        try:
            return self._index_map[char]
        except KeyError:
            return None

    # X is df["normalized"] from the mushaf dataset
    # very specific type: pd.Series[str] unnecessary.
    def fit(self, X: Iterable[str], y=None) -> Self:
        """Fit the vectorizer instance to the data X by building the alphabet."""

        # alternative? X.apply(set), set()
        unique_chars: Set[str] = reduce(lambda a, b: set((*a, *b)), X)
        final_alphabet: List[str] = self.control_tokens + list(unique_chars)
        self.vocabulary_ = sorted(final_alphabet, key=self.collator.getSortKey)

        # Build lookup dicts for fast mappings
        self._index_map: Dict[str, int] = {
            char: idx for idx, char in enumerate(self.vocabulary_)
        }
        self._char_map: Dict[int, str] = {
            idx: char for char, idx in self._index_map.items()
        }

        return self

    def transform(
        self,
        text: str,
        one_hot: bool = False,
        # padding: bool = True,
        # max_len: int = 20,  # only optional when padding is False
    ) -> List[int]:
        """
        Convert `text` into a list of integer indices.
        Unknown characters are mapped to `<unk>`.
        """
        indices = [
            self._index_map.get(ch, self.control_tokens.index("<unk>")) for ch in text
        ]

        one_hot_indices: List[int] = []
        if one_hot:
            vocab_size = len(self.vocabulary_)
            for idx in indices:
                one_hot_vector = [0] * vocab_size
                one_hot_vector[idx] = 1
                one_hot_indices.extend(one_hot_vector)
            return one_hot_indices

        # Pad or truncate to max_len
        # if padding and len(indices) < max_len:
        # indices += [self._index_map["<pad>"]] * (max_len - len(indices))
        # else:
        # indices = indices[:max_len]

        """clever padding method from the O'Reilly book:

            out_vector = np.zeros(vector_length, dtype=np.int64)
            out_vector[:len(indices)] = indices
            out_vector[len(indices):] = self.cbow_vocab.mask_index
        """

        return indices

    def inverse_transform(self, indices: List[int]) -> List[str]:
        """Convert a list of integer indices back to the original list of roots."""
        return [self._char_map.get(idx, "<unk>") for idx in indices]
        # return "".join(chars)


# TODO
# @classmethod
# def from_serializable(cls, contents):
# """ instantiates the Vocabulary from a serialized dictionary """
# return cls(**contents)

# def def to_serializable(self):
# """ returns a dictionary that can be serialized """ Not necessarily saving a file.
