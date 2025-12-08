import traceback
from typing import Literal

import pandas as pd
from rich.console import Console

console = Console()


class MushafDataProvider:
    """Data provider for al-Mus'haf dataset."""

    # 'snappy', 'gzip', 'brotli', 'lz4', 'zstd'
    # lzo is not supported in the C++ implementation of PyArrow...
    compression_type = "snappy"  # pyarrow's default for writing files

    def __init__(self, csv_file_path: str) -> None:
        # TODO path is valid path-like string
        self.file_path: str = csv_file_path
        self.df: pd.DataFrame | None = None

    def load_csv(self, encoding="windows-1256", sep=";") -> bool:
        """al-MusHaf's CSV format is encoded in the Windows-1256 character set and separated with semi-colons.
        https://en.wikipedia.org/wiki/Windows-1256
        """
        try:
            self.df = pd.read_csv(self.file_path, encoding=encoding, sep=sep)
            return True

        # TODO handle exceptions more specifically, not merely the base exception
        except Exception as e:
            console.print(f"[bold red]Loading error![/bold red] {e}")
            traceback.print_exc()
            # Or, traceback.print_exception(type(ex), ex, ex.__traceback__, file=sys.stdout)

            return False
        # finally:

    def prepare_roots(
        self,
        classification: Literal["strong", "weak"] = "strong",
        radicals: Literal[2, 3, 4] = 3,
    ) -> pd.DataFrame:
        """Prepare the dataframe for training by filtering and transforming the data.

        Args:
            classification (Literal["strong", "weak"], optional): Filter roots by classification. Defaults to "strong".
            radicals (Literal[2, 3, 4], optional): Filter roots by radical count. Defaults to 3.

        Raises:
            ValueError: If the dataframe is not loaded properly.

        Returns:
            pd.DataFrame: The filtered and transformed dataframe.
        """
        try:
            loaded: bool = False  # self.df is not None

            #  load if not already
            if self.df is None:
                loaded = self.load_csv()

            if loaded:
                # filter the in-memory data set
                if classification == "strong":
                    exclude_roots_with: list[str] = ["#"]
                    # exclude_roots_with: list[str] = ["#", "و", "ء", "ي"]
                    regex_pattern: str = "|".join(exclude_roots_with)

                    # Select rows where the mask is False (i.e., the column does NOT contain any of the strings ^)
                    root_type_mask = self.df["Root"].str.contains(
                        regex_pattern, case=False, na=False
                    )
                    self.df = self.df[~root_type_mask]

                # keep only roots with specific radical sizes
                root_radicals_mask = self.df["Root"].str.len() == radicals
                self.df = self.df[root_radicals_mask]

                # Remove 3-character roots where the 2nd and 3rd characters are the same
                # if radicals == 3:
                # Filter out roots where root[1] == root[2]
                # duplicate_char_mask = (
                # self.df["Root"].str[1] == self.df["Root"].str[2]
                # )
                # self.df = self.df[~duplicate_char_mask]

                # don't repeat the same word-root combinations. However, we will have the same roots appearing in different words.
                self.df.drop_duplicates(
                    subset=["Stem", "Root"],
                    # "Stem pattern", so we avoid duplicate normalized, but are a subjunctive verb pattern...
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
                self.df.dropna(inplace=True)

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
            console.print(f"[bold red]Error![/bold red] {e}")
            traceback.print_exc()

    def save(self, file_name: str) -> bool:
        """
        Store the filtered dataframe to disk as a compressed parquet format.
        Columnar since we want to separate the label ("Root") column as a separate vector for training.
        """

        try:
            self.df.to_parquet(
                path=file_name, engine="pyarrow", compression="gzip", index=False
            )
        except Exception as e:
            console.print(f"[bold red]Error![/bold red] {e}")
            return False

        return True
