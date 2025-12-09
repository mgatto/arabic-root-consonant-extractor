from functools import reduce
from typing import Dict, Iterable, List, Optional, Self, Set

from icu import Collator, Locale
from sklearn.base import BaseEstimator, TransformerMixin


class ArabicCharVectorizer(BaseEstimator, TransformerMixin):
    """a character-level vectorizer for Arabic text."""

    def __init__(self, locale: str) -> None:
        self.collator = Collator.createInstance(Locale(locale))
        self.vocabulary_: List[str] = []

        self._index_map: Dict[str, int] = {}
        self._char_map: Dict[int, str] = {}

        # pad=0 and unk=1, very good.
        # space is an alias for control token <eos> or </s>
        #! Do not add any more here else it will break the model's assumptions of 38 char dimensions.
        self._control_tokens: List[str] = ["<pad>", "<unk>", " "]

    def __repr__(self):
        return f"ArabicCharVectorizer(vocabulary_len={len(self.vocabulary_)})"

    def __str__(self):
        return f"ArabicCharVectorizer(vocabulary_len={len(self.vocabulary_)})"

    def index_of(self, char: str) -> Optional[int]:
        """Get the index of a character in the vocabulary, or None if not found."""
        try:
            return self._index_map[char]
        except KeyError:
            return None

    @property
    def idx_to_char(self) -> Dict[int, str]:
        """Expose index to character mapping."""
        return self._char_map

    @property
    def control_tokens(self) -> List[str]:
        """Expose control tokens."""
        return self._control_tokens

    # X is df["root"] from the mushaf dataset
    # very specific type: pd.Series[str] seems unnecessary.
    def fit(self, X: Iterable[str], y=None) -> Self:
        """Fit the vectorizer instance to the data X by building the alphabet."""

        # alternative? X.apply(set), set()
        unique_chars: Set[str] = reduce(lambda a, b: set((*a, *b)), X)
        final_alphabet: List[str] = self._control_tokens + list(unique_chars)
        self.vocabulary_ = sorted(final_alphabet, key=self.collator.getSortKey)

        # Build lookup dicts for fast mappings
        self._index_map = {char: idx for idx, char in enumerate(self.vocabulary_)}
        self._char_map = {idx: char for char, idx in self._index_map.items()}

        return self

    def transform(
        self,
        text: str,
        one_hot: bool = False,
    ) -> List[int]:
        """
        Convert `text` into a list of integer indices. Unknown characters are mapped to `<unk>`.
        """
        # This will still work if text is an array of root characters, not just a joined string.
        # TODO update type hint? Isn't it better when it's just one type of input? Hmmm.
        indices = [
            self._index_map.get(ch, self._control_tokens.index("<unk>")) for ch in text
        ]

        one_hot_indices: List[int] = []
        if one_hot:
            vocab_size = len(self.vocabulary_)

            for idx in indices:
                one_hot_vector = [0] * vocab_size
                one_hot_vector[idx] = 1
                one_hot_indices.extend(one_hot_vector)

            return one_hot_indices

        return indices

    def inverse_transform(self, indices: List[int]) -> List[str]:
        """Convert a list of integer indices back to the original list of roots."""
        return [self._char_map.get(idx, "<unk>") for idx in indices]
