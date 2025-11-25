import traceback
from typing import Literal

import pandas as pd

# import pyarrow as pa
# import pyarrow.parquet as pq

# import torch


class MushafDataProvider:
    """Data provider for al-Mus'haf dataset."""

    # ‘snappy’, ‘gzip’, ‘brotli’, ‘lz4’, ‘zstd’
    # lzo is not supported in the C++ implementation of PyArrow...
    compression_type = "snappy"  # same as pyarrow's default (?)

    """
    """

    def __init__(self, csv_file_path: str) -> None:
        # TODO path is valid path-like string
        self.file_path: str = csv_file_path
        self.df: pd.DataFrame | None = None

    """
    al-MusHaf's CSV format is custom encoded in this default charset and separated with semi-colons.
    https://en.wikipedia.org/wiki/Windows-1256
    """

    def load_csv(self, encoding="windows-1256", sep=";") -> bool:
        try:
            self.df = pd.read_csv(self.file_path, encoding=encoding, sep=sep)
            return True

        # TODO handle exceptions more specifically, not merely the base exception
        except Exception as e:
            print("loading error!", e)
            traceback.print_exc()
            # Or, traceback.print_exception(type(ex), ex, ex.__traceback__, file=sys.stdout)

            return False
        # finally:

    """
    """

    def prepare_roots(
        self,
        classification: Literal["strong", "weak"] = "strong",
        radicals: Literal[2, 3, 4] = 3,
    ) -> pd.DataFrame:
        try:
            loaded: bool = False  # self.df is not None

            # TODO load if not already
            if self.df is None:
                loaded = self.load_csv()

            if loaded:
                # filter the in-memory data set
                if classification == "strong":
                    exclude_roots_with: list[str] = ["#", "و", "ء", "ي"]
                    regex_pattern: str = "|".join(exclude_roots_with)

                    # Select rows where the mask is False (i.e., the column does NOT contain any of the strings ^)
                    root_type_mask = self.df["Root"].str.contains(
                        regex_pattern, case=False, na=False
                    )
                    self.df = self.df[~root_type_mask]

                # keep only roots with specific radical sizes
                root_radicals_mask = self.df["Root"].str.len() == radicals
                self.df = self.df[root_radicals_mask]

                # don't repeat the same word-root combinations. However, we will have the same roots appearing in different words.
                self.df.drop_duplicates(
                    subset=["word", "Stem", "Stem pattern", "Root"],
                    keep="first",
                    inplace=True,
                )

                # keep only these columns
                self.df = self.df.loc[:, ["word", "Stem", "Stem pattern", "Root"]]
                self.df.rename(
                    columns={
                        "Stem": "normalized",
                        "Stem pattern": "pattern",
                        "Root": "root",
                    },
                    inplace=True,
                )

                # Don't bother with rows with empty cells
                self.df.dropna()

                # re-encode as UTF-8
                for col in self.df.columns:
                    # Check if the column contains string-like data first
                    if self.df[col].dtype == "object":
                        self.df[col] = (
                            self.df[col]
                            .str.encode("utf-8", errors="ignore")
                            .str.decode("utf-8")
                        )

                # break up the root into a list
                self.df["root"] = self.df["root"].apply(list)

                return self.df
            else:
                raise ValueError("Dataframe not loaded properly.")

        except Exception as e:
            print("error!", e)
            traceback.print_exc()

    """
    Store the filtered dataframe to disk as a compressed parquet format.
    Columnar since we want to separate the label ("Root") col as a separate vector for training.
    """

    def save(self, file_name: str) -> bool:
        try:
            self.df.to_parquet(
                path=file_name, engine="pyarrow", compression="gzip", index=False
            )
        except Exception as e:
            print("error!", e)
            return False

        return True
