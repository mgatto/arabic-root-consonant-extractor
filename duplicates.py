#!/usr/bin/env python3
"""
Script to find duplicate words across train, validation, and test sets.

Examines the 'normalized' column in each set and identifies words that appear
in multiple sets (train/val, train/test, val/test, or all three).
"""

import pandas as pd
import torch
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from torch.utils.data import random_split

from mushaf_dataset import MushafDataset
from utils import setup_device

console = Console()


def find_duplicates():
    """Find and report duplicate words across train, validation, and test sets."""

    # Load the dataset
    try:
        roots_df = pd.read_parquet("data/mushaf_roots_dataset.parquet")
        console.print("[green]Loaded dataset from parquet file.[/green]\n")
    except FileNotFoundError:
        console.print(
            "[bold red]Error: data/mushaf_roots_dataset.parquet not found.[/bold red]"
        )
        console.print(
            "[yellow]Please run main.py first to create the dataset.[/yellow]"
        )
        return

    # Create the dataset object (same as in main.py)
    roots_dataset = MushafDataset(roots_df, locale="ar_AE.UTF-8")

    # Create splits with the same seed as main.py
    device, device_version = setup_device()
    split_sizes = [0.80, 0.10, 0.10]
    train_set, validation_set, test_set = random_split(
        roots_dataset,
        lengths=split_sizes,
        generator=torch.Generator(device=device).manual_seed(2024),
    )

    console.print(f"[cyan]Train samples: {len(train_set)}[/cyan]")
    console.print(f"[cyan]Validation samples: {len(validation_set)}[/cyan]")
    console.print(f"[cyan]Test samples: {len(test_set)}[/cyan]")
    console.print()

    # Extract normalized words from each set
    # Access the underlying dataframe using the indices from random_split
    train_indices = set(train_set.indices)
    val_indices = set(validation_set.indices)
    test_indices = set(test_set.indices)

    # Get normalized words for each set
    train_words = set(roots_df.iloc[list(train_indices)]["normalized"].unique())
    val_words = set(roots_df.iloc[list(val_indices)]["normalized"].unique())
    test_words = set(roots_df.iloc[list(test_indices)]["normalized"].unique())

    console.print(f"[cyan]Unique words in train set: {len(train_words)}[/cyan]")
    console.print(f"[cyan]Unique words in validation set: {len(val_words)}[/cyan]")
    console.print(f"[cyan]Unique words in test set: {len(test_words)}[/cyan]")
    console.print()

    # Find duplicates
    train_val_duplicates = train_words & val_words
    train_test_duplicates = train_words & test_words
    val_test_duplicates = val_words & test_words
    all_three_duplicates = train_words & val_words & test_words

    # Report findings
    console.print("\n")
    console.print(
        Panel.fit(
            "[bold cyan]DUPLICATE WORDS ANALYSIS[/bold cyan]", border_style="cyan"
        )
    )
    console.print()

    console.print(
        f"[bold]Words in both TRAIN and VALIDATION:[/bold] {len(train_val_duplicates)}"
    )
    if train_val_duplicates:
        console.print("  [yellow]Duplicates:[/yellow]")
        for word in sorted(train_val_duplicates):
            console.print(f"    - [cyan]{word}[/cyan]")
    console.print()

    console.print(
        f"[bold]Words in both TRAIN and TEST:[/bold] {len(train_test_duplicates)}"
    )
    if train_test_duplicates:
        console.print("  [yellow]Duplicates:[/yellow]")
        for word in sorted(train_test_duplicates):
            # Find rows with this word in train set
            train_rows = roots_df.iloc[list(train_indices)]
            train_matches = train_rows[train_rows["normalized"] == word]

            # Find rows with this word in test set
            test_rows = roots_df.iloc[list(test_indices)]
            test_matches = test_rows[test_rows["normalized"] == word]

            # Get pattern and root from train set (first occurrence)
            if not train_matches.empty:
                pattern = train_matches.iloc[0]["pattern"]
                root = "".join(train_matches.iloc[0]["root"])
            else:
                pattern = "N/A"
                root = "N/A"

            console.print(f"    - [cyan]{word}[/cyan]")
            console.print(f"      [green]Pattern:[/green] {pattern}")
            console.print(f"      [green]Root:[/green] {root}")

            # Show if pattern/root differ between train and test
            if not test_matches.empty:
                test_pattern = test_matches.iloc[0]["pattern"]
                test_root = "".join(test_matches.iloc[0]["root"])
                if pattern != test_pattern or root != test_root:
                    console.print(
                        f"      [yellow](Note: In test set - Pattern: {test_pattern}, Root: {test_root})[/yellow]"
                    )
    console.print()

    console.print(
        f"[bold]Words in both VALIDATION and TEST:[/bold] {len(val_test_duplicates)}"
    )
    if val_test_duplicates:
        console.print("  [yellow]Duplicates:[/yellow]")
        for word in sorted(val_test_duplicates):
            console.print(f"    - [cyan]{word}[/cyan]")
    console.print()

    console.print(
        f"[bold]Words in ALL THREE sets (TRAIN, VALIDATION, TEST):[/bold] {len(all_three_duplicates)}"
    )
    if all_three_duplicates:
        console.print("  [yellow]Duplicates:[/yellow]")
        for word in sorted(all_three_duplicates):
            console.print(f"    - [cyan]{word}[/cyan]")
    console.print()

    # Summary statistics
    total_duplicates = len(
        train_val_duplicates | train_test_duplicates | val_test_duplicates
    )
    console.print("\n")
    console.print(Panel.fit("[bold cyan]SUMMARY[/bold cyan]", border_style="cyan"))

    summary_table = Table(show_header=False, box=None)
    summary_table.add_column("Metric", style="cyan")
    summary_table.add_column("Value", style="green")
    summary_table.add_row(
        "Total unique words with duplicates across sets", str(total_duplicates)
    )
    summary_table.add_row(
        "Total unique words across all sets",
        str(len(train_words | val_words | test_words)),
    )
    summary_table.add_row(
        "Percentage of words that are duplicates",
        f"{total_duplicates / len(train_words | val_words | test_words) * 100:.2f}%",
    )
    console.print(summary_table)
    console.print()

    # Additional analysis: show which sets each duplicate appears in
    if total_duplicates > 0:
        console.print("\n")
        console.print(
            Panel.fit(
                "[bold cyan]DETAILED DUPLICATE BREAKDOWN[/bold cyan]",
                border_style="cyan",
            )
        )
        console.print()

        all_duplicates = (
            train_val_duplicates | train_test_duplicates | val_test_duplicates
        )

        breakdown_table = Table(
            title="Duplicate Words by Set",
            show_header=True,
            header_style="bold magenta",
        )
        breakdown_table.add_column("Word", style="cyan")
        breakdown_table.add_column("Appears In", style="green")

        for word in sorted(all_duplicates):
            sets = []
            if word in train_words:
                sets.append("TRAIN")
            if word in val_words:
                sets.append("VAL")
            if word in test_words:
                sets.append("TEST")
            breakdown_table.add_row(word, ", ".join(sets))

        console.print(breakdown_table)


if __name__ == "__main__":
    find_duplicates()
