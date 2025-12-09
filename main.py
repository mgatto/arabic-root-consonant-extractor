import argparse
import os
import random
import sys

import pandas as pd
import torch
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, random_split

from mushaf_data_provider import MushafDataProvider
from mushaf_dataset import MushafDataset
from roots_generator_model import RootsGeneratorModel
from utils import (
    predict_stem,
    print_info,
    print_loss,
    print_model,
    setup_device,
    train_model,
)

console = Console(highlight=False)

if __name__ == "__main__":
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description="Train or load Arabic root prediction model"
    )
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Force retraining even if a saved model exists",
    )
    parser.add_argument(
        "--rebuild-data",
        action="store_true",
        help="Force rebuilding the dataset even if parquet file exists",
    )
    parser.add_argument(
        "--info",
        action="store_true",
        help="Display comprehensive help information and exit",
    )
    parser.add_argument(
        "--roots",
        action="store_true",
        help="Run evaluation on the test dataset (loads saved model if available)",
    )
    args = parser.parse_args()

    # Display help information if requested
    if args.info:
        print_info()
        sys.exit(0)

    # print(f"PyTorch version: {torch.__version__}\n")

    SPLIT_SIZES = [0.80, 0.10, 0.10]
    BATCH_SIZE = 16  # try 16 for more stable "learning".
    NUM_EPOCHS = 100
    LEARNING_RATE = 0.0015
    MODEL_PATH = "models/best_root_predictor.pth"
    NUM_PREDICTIONS = 100  # how many predictions to show

    device, device_version = setup_device()
    console.log(f"[bold green]Using device = {device} ({device_version})[/bold green]")

    # Load and filter the al-Mus'haf dataset to only the relevant columns.
    # If the parquet file already exists, skip filtering (unless --rebuild-data is specified).
    if args.rebuild_data:
        console.print(
            "[yellow]--rebuild-data flag specified. Rebuilding dataset from CSV...[/yellow]\n"
        )
        provider = MushafDataProvider(
            "data/Al-Mus'haf_Corpus_Arabic_standard_tagset.csv"
        )
        roots_df = provider.prepare_roots(classification="strong", radicals=3)
        roots_df.to_parquet("data/mushaf_roots_dataset.parquet")
        console.print("[green]Dataset rebuilt and saved to parquet file.[/green]\n")
    else:
        try:
            roots_df: pd.DataFrame = pd.read_parquet(
                "data/mushaf_roots_dataset.parquet"
            )
            console.print(
                "[green]Parquet file found. Loaded Arabic Mushaf dataset from disk.[/green]\n"
            )
        except FileNotFoundError as fne:
            # Create the dataset and save it to disk
            console.print(
                "[yellow]Parquet file not found. Creating Arabic Mushaf dataset...[/yellow]",
                fne,
                "\n",
            )
            provider = MushafDataProvider(
                "data/Al-Mus'haf_Corpus_Arabic_standard_tagset.csv"
            )
            roots_df = provider.prepare_roots(classification="strong", radicals=3)
            roots_df.to_parquet("data/mushaf_roots_dataset.parquet")
        except (RuntimeError, OSError) as e:
            console.print(
                f"[bold red]Cannot continue. Error loading or creating the Arabic Mushaf dataset:[/bold red] {e}"
            )
            sys.exit(1)

    # Create the Arabic Mushaf dataset object for PyTorch.
    roots_dataset = MushafDataset(roots_df, locale="ar_AE.UTF-8")

    # split the Arabic Mushaf dataset into training, validation, and test sets now.
    train_set, validation_set, test_set = random_split(
        roots_dataset,
        lengths=SPLIT_SIZES,
        generator=torch.Generator(device=device).manual_seed(2024),
        # this manual_seed ensures reproducibility of the splits = we get the same splits each run.
    )
    console.print(
        f"[cyan]train samples = {len(train_set)}, validation samples = {len(validation_set)}, test samples = {len(test_set)}[/cyan]\n"
    )

    train_set_loader = DataLoader(
        train_set,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator(device=device),
    )

    test_set_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False)

    validation_set_loader = DataLoader(
        validation_set, batch_size=BATCH_SIZE, shuffle=False
    )

    # Initialize model
    # Note: should be 38 for this Arabic dataset since various alifs are treated as separate characters, plus our control tokens.
    vocab_size = len(roots_dataset.char_vectorizer.vocabulary_)
    # input_dim = roots_dataset.max_len * 38

    """
    "The number of hidden neurons should be 2/3 the size of the input layer, plus the size of the output layer."
    """

    # Calculate label_dim: one-hot encoding of 3-character root = vocab_size * 3
    # vocab_size includes control tokens (<pad>, <unk>, space) plus unique Arabic characters
    label_dim = vocab_size * 3

    # Initialize model with learned character embeddings
    model = RootsGeneratorModel(
        max_word_len=roots_dataset.max_len,  # maximum word length in dataset
        char_dim=64,  # embedding dimension per character (64 is optimal for character-level models?)
        hidden_dim=192,  # determined by trial and error and is in the middle of the range of 128-256
        num_layers=2,
        output_chars=3,  # triliteral root, so 3 characters in the root
        alphabet_size=vocab_size,  # vocab_size characters in this dataset (includes control tokens)
        dropout=0.5,
        label_dim=label_dim,  # one-hot encoded roots: vocab_size * 3 characters
        padding_idx=roots_dataset.char_vectorizer.index_of("<pad>"),
    )

    # Load saved model if it exists (unless --retrain is specified)
    if args.retrain and os.path.exists(MODEL_PATH):
        console.print(
            f"\n[yellow]--retrain flag specified. Ignoring saved model at {MODEL_PATH} and training from scratch...[/yellow]\n"
        )

    if os.path.exists(MODEL_PATH) and not args.retrain:
        console.print(f"\n[cyan]Loading saved model from {MODEL_PATH}...[/cyan]")
        try:
            model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
            model = model.to(device)
            console.print(
                f"[green]Model loaded successfully from {MODEL_PATH}[/green]\n"
            )
            # Skip training if model was loaded
            training_losses = []
            validation_losses = []
        except (RuntimeError, OSError) as e:
            console.print(f"[bold red]Error loading model:[/bold red] {e}")
            console.print("[yellow]Proceeding with training from scratch...[/yellow]\n")

            # Train model instead
            training_losses, validation_losses = train_model(
                model,
                train_set_loader,
                validation_set_loader,
                num_epochs=NUM_EPOCHS,
                learning_rate=LEARNING_RATE,
                device=device,
            )
    else:
        # Model file not found - train from scratch
        if not args.retrain:
            console.print(
                f"\n[yellow]Warning: Saved model not found at {MODEL_PATH}. Training the model from scratch...[/yellow]\n"
            )
        # Train model
        training_losses, validation_losses = train_model(
            model,
            train_set_loader,
            validation_set_loader,
            num_epochs=NUM_EPOCHS,
            learning_rate=LEARNING_RATE,
            device=device,
        )

    # Output model metadata
    print_model(
        model=model,
        vocab_size=vocab_size,
        train_set_len=len(train_set),
        validation_set_len=len(validation_set),
        test_set_len=len(test_set),
        batch_size=BATCH_SIZE,
        num_epochs=NUM_EPOCHS,
        learning_rate=LEARNING_RATE,
        device=device,
    )

    # Training results (only print if model was retrained)
    if args.retrain:
        print_loss(training_losses, validation_losses)

    # Evaluate model on test set
    console.print("\n")
    console.print(
        Panel.fit(
            "[bold cyan]TESTING MODEL ON TEST SET[/bold cyan]", border_style="cyan"
        )
    )

    model.eval()
    model = model.to(device)

    all_predicted_roots = []
    all_actual_roots = []
    all_predicted_chars = []
    all_actual_chars = []
    all_dataset_indices = []  # Store dataset indices in shuffled order for display

    # Shuffle test set indices for display (evaluation still uses all samples)
    shuffled_test_indices = list(test_set.indices)
    random.shuffle(shuffled_test_indices)

    with torch.inference_mode():
        for original_idx in shuffled_test_indices:
            # Find the position of original_idx in test_set.indices to get the word vector
            position_in_test_set = test_set.indices.index(original_idx)
            word_vector, _ = test_set[position_in_test_set]

            # Get the actual dataset index (random_split uses indices mapping)
            dataset_idx = original_idx
            all_dataset_indices.append(dataset_idx)

            # Get the word text and actual root from the original dataset
            word_row = roots_df.iloc[dataset_idx]
            actual_root = "".join(word_row["root"])
            all_actual_roots.append(actual_root)
            all_actual_chars.extend(list(actual_root))

            # Predict the root
            predicted_root_indices = predict_stem(
                model,
                word_vector,
                labels=None,
                device=device,
                idx_to_char=roots_dataset.char_vectorizer.idx_to_char,
            )

            # Convert indices to characters
            predicted_root = "".join(predicted_root_indices)
            all_predicted_roots.append(predicted_root)
            all_predicted_chars.extend(list(predicted_root))

    # Calculate metrics
    # Root-level metrics (exact match)
    root_exact_matches = [
        pred == actual for pred, actual in zip(all_predicted_roots, all_actual_roots)
    ]
    root_accuracy = sum(root_exact_matches) / len(root_exact_matches)

    # Character-level metrics
    char_accuracy = accuracy_score(all_actual_chars, all_predicted_chars)

    # For F1, precision, recall - need to handle multi-class classification
    # Get unique characters from both predicted and actual
    all_unique_chars = sorted(set(all_actual_chars + all_predicted_chars))
    char_to_idx = {char: idx for idx, char in enumerate(all_unique_chars)}

    # Convert to indices for sklearn metrics
    actual_char_indices = [char_to_idx[char] for char in all_actual_chars]
    predicted_char_indices = [char_to_idx[char] for char in all_predicted_chars]

    # Calculate metrics with average='weighted' for multi-class
    char_f1 = f1_score(
        actual_char_indices,
        predicted_char_indices,
        average="weighted",
        zero_division=0,
    )
    char_precision = precision_score(
        actual_char_indices,
        predicted_char_indices,
        average="weighted",
        zero_division=0,
    )
    char_recall = recall_score(
        actual_char_indices,
        predicted_char_indices,
        average="weighted",
        zero_division=0,
    )

    # Print results
    console.print("\n[bold]Test Set Evaluation Results:[/bold]")
    console.print(f"  [cyan]Total test samples:[/cyan] {len(test_set):,}")

    metrics_table = Table(
        title="Evaluation Metrics", show_header=True, header_style="bold magenta"
    )
    metrics_table.add_column("Metric", style="cyan")
    metrics_table.add_column("Value", style="green")

    metrics_table.add_row(
        "Root-level Exact Match Accuracy",
        f"{root_accuracy:.4f} ({sum(root_exact_matches)}/{len(root_exact_matches)})",
    )
    metrics_table.add_row("Character-level Accuracy", f"{char_accuracy:.4f}")
    metrics_table.add_row("F1 Score (weighted)", f"{char_f1:.4f}")
    metrics_table.add_row("Precision (weighted)", f"{char_precision:.4f}")
    metrics_table.add_row("Recall (weighted)", f"{char_recall:.4f}")

    console.print("\n")
    console.print(metrics_table)

    # Show some example predictions
    predictions_table = Table(
        title=f"Sample Predictions (first {NUM_PREDICTIONS})",
        show_header=True,
        header_style="bold magenta",
    )
    predictions_table.add_column("Status", style="bold", justify="center")
    predictions_table.add_column("Word", style="cyan")
    predictions_table.add_column("Actual Root", style="cyan")
    predictions_table.add_column(
        "Predicted Root", style="white"
    )  # Default, will be overridden by markup

    for i in range(min(NUM_PREDICTIONS, len(all_predicted_roots))):
        dataset_idx = all_dataset_indices[i]
        word_text = roots_df.iloc[dataset_idx]["normalized"]
        is_correct = all_predicted_roots[i] == all_actual_roots[i]
        status = "[green]✓[/green]" if is_correct else "[red]✗[/red]"

        # Color predicted root: green if correct, red if incorrect
        predicted_root_display = (
            f"[green]{all_predicted_roots[i]}[/green]"
            if is_correct
            else f"[red]{all_predicted_roots[i]}[/red]"
        )
        predictions_table.add_row(
            status, word_text, all_actual_roots[i], predicted_root_display
        )

    console.print("\n")
    console.print(predictions_table)
    console.print()
