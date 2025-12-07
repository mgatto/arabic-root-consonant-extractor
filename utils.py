import os
from datetime import datetime

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()
# Use non-interactive backend for headless environments (e.g., Docker)
matplotlib.use("Agg")


def setup_device() -> tuple[torch.device, str]:
    """Setup the device to use for the model.

    Returns:
        tuple: (device, version_info) where:
            - device: The device to use for the model
            - version_info: String describing the device version (CUDA version, MPS, or CPU with PyTorch version)
    """
    default_device = torch.device("cpu")
    version_info = f"CPU (PyTorch {torch.__version__})"

    if torch.cuda.is_available():
        default_device = torch.device("cuda")
        cuda_version = (
            torch.version.cuda if hasattr(torch.version, "cuda") else "unknown"
        )
        version_info = f"CUDA {cuda_version} (PyTorch {torch.__version__})"
    elif torch.backends.mps.is_available() and torch.backends.mps.is_built():
        default_device = torch.device("mps")
        version_info = f"MPS (PyTorch {torch.__version__})"

    torch.set_default_device(default_device)

    return default_device, version_info


def predict_stem(
    model: nn.Module,
    word_vector: np.ndarray | torch.Tensor,
    labels: np.ndarray | torch.Tensor | None = None,
    device: str = "cpu",
    idx_to_char: dict[int, str] | None = None,
) -> list[int] | list[str]:
    """
    Predict stem from character indices.

    Args:
        model: trained model
        word_vector: character indices as numpy array or torch tensor of shape (max_word_len,) or (batch_size, max_word_len)
        labels: one-hot label tensor of shape (label_dim,) or (batch_size, label_dim). If None, uses zeros.
        device: device to run inference on
        idx_to_char: optional mapping from indices to characters

    Returns:
        predicted_stem: predicted stem (indices or characters)
    """
    model.eval()
    model = model.to(device)

    if isinstance(word_vector, np.ndarray):
        word_vector = torch.tensor(word_vector, dtype=torch.long)
    elif not isinstance(word_vector, torch.Tensor):
        word_vector = torch.tensor(word_vector, dtype=torch.long)

    if len(word_vector.shape) == 1:
        word_vector = word_vector.unsqueeze(0)  # Add batch dimension

    word_vector = word_vector.to(device)

    # Handle labels - if None, create zero tensor (must be float32 for linear layers)
    if labels is None:
        batch_size = word_vector.shape[0]
        label_dim = model.label_dim
        labels = torch.zeros(batch_size, label_dim, device=device, dtype=torch.float32)
    else:
        if isinstance(labels, np.ndarray):
            labels = torch.tensor(labels, dtype=torch.float32)
        if len(labels.shape) == 1:
            labels = labels.unsqueeze(0)  # Add batch dimension

        labels = labels.to(device)

    with torch.inference_mode():
        output = model(word_vector, labels)  # (1, 3, alphabet_size)

        # Get predicted characters
        predicted_indices = torch.argmax(output, dim=-1)  # (1, 3)
        predicted_indices = predicted_indices.squeeze(0).cpu().numpy()

        if idx_to_char:
            predicted_stem = [idx_to_char[idx] for idx in predicted_indices]
            return predicted_stem
        else:
            return predicted_indices


def train_model(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    num_epochs: int = 100,
    learning_rate: float = 0.001,
    device: str | torch.device = "cpu",
) -> tuple[list[float], list[float]]:
    """
    Training function for the stem predictor model.
    Handles one-hot encoded labels from MushafDataset.
    """
    model = model.to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )

    best_val_loss = float("inf")
    train_losses = []
    val_losses = []

    # Early stopping parameters
    early_stopping_patience = 10  # Stop if no improvement for 10 epochs
    epochs_without_improvement = 0

    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0.0

        for words, target_labels in train_loader:
            words = words.to(device)
            target_labels = target_labels.to(device)

            # Reshape labels to (batch_size, label_dim) for model input
            batch_size = words.shape[0]
            label_dim = model.label_dim

            if len(target_labels.shape) == 1:
                # If labels are flattened, reshape to (batch_size, label_dim)
                labels = target_labels.view(batch_size, -1)
                if labels.shape[1] != label_dim:
                    # Pad or truncate to label_dim
                    if labels.shape[1] < label_dim:
                        padding = torch.zeros(
                            batch_size,
                            label_dim - labels.shape[1],
                            device=labels.device,
                            dtype=labels.dtype,
                        )
                        labels = torch.cat([labels, padding], dim=1)
                    else:
                        labels = labels[:, :label_dim]
            else:
                labels = target_labels.view(batch_size, -1)
                if labels.shape[1] != label_dim:
                    if labels.shape[1] < label_dim:
                        padding = torch.zeros(
                            batch_size,
                            label_dim - labels.shape[1],
                            device=labels.device,
                            dtype=labels.dtype,
                        )
                        labels = torch.cat([labels, padding], dim=1)
                    else:
                        labels = labels[:, :label_dim]

            optimizer.zero_grad()

            # Forward pass - use ZEROS for labels during training (not ground truth)
            # This matches inference time and prevents distribution shift
            # The model should learn to predict roots from words alone
            # Labels must be float32 for linear layers (MPS requirement)
            training_labels = torch.zeros(
                batch_size, label_dim, device=device, dtype=torch.float32
            )
            outputs = model(words, training_labels)  # (batch_size, 3, alphabet_size)

            # Reshape outputs and target_labels for loss calculation
            # Outputs: (batch_size, 3, alphabet_size)
            # Target labels from MushafDataset: one-hot encoded, shape depends on vectorizer
            outputs_flat = outputs.view(batch_size, -1)  # (batch_size, 3*alphabet_size)

            # Ensure target_labels match output shape for loss
            if len(target_labels.shape) == 1:
                target_labels = (
                    target_labels.unsqueeze(0)
                    if target_labels.shape[0] != batch_size
                    else target_labels
                )
            elif target_labels.shape[0] != batch_size:
                target_labels = target_labels.view(batch_size, -1)

            # Match dimensions: if target_labels are (batch_size, 3*vocab_size) or need reshaping
            if target_labels.shape[1] != outputs_flat.shape[1]:
                target_labels = target_labels.view(batch_size, -1)
                if target_labels.shape[1] < outputs_flat.shape[1]:
                    padding = torch.zeros(
                        batch_size,
                        outputs_flat.shape[1] - target_labels.shape[1],
                        device=target_labels.device,
                        dtype=target_labels.dtype,
                    )
                    target_labels = torch.cat([target_labels, padding], dim=1)
                elif target_labels.shape[1] > outputs_flat.shape[1]:
                    target_labels = target_labels[:, : outputs_flat.shape[1]]

            loss = criterion(outputs_flat, target_labels)

            # Backward pass
            loss.backward()

            # without this, the loss never decreases
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=1.0, norm_type=2
            )
            optimizer.step()

            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        # Validation phase
        model.eval()
        val_loss = 0.0

        with torch.inference_mode():
            for words, target_labels in val_loader:
                words = words.to(device)
                target_labels = target_labels.to(device)

                # Reshape labels to (batch_size, label_dim) for model input
                batch_size = words.shape[0]
                label_dim = model.label_dim
                if len(target_labels.shape) == 1:
                    labels = target_labels.view(batch_size, -1)
                    if labels.shape[1] != label_dim:
                        if labels.shape[1] < label_dim:
                            padding = torch.zeros(
                                batch_size,
                                label_dim - labels.shape[1],
                                device=labels.device,
                                dtype=labels.dtype,
                            )
                            labels = torch.cat([labels, padding], dim=1)
                        else:
                            labels = labels[:, :label_dim]
                else:
                    labels = target_labels.view(batch_size, -1)
                    if labels.shape[1] != label_dim:
                        if labels.shape[1] < label_dim:
                            padding = torch.zeros(
                                batch_size,
                                label_dim - labels.shape[1],
                                device=labels.device,
                                dtype=labels.dtype,
                            )
                            labels = torch.cat([labels, padding], dim=1)
                        else:
                            labels = labels[:, :label_dim]

                # Forward pass - use ZEROS for labels during validation (matches inference)
                # Labels must be float32 for linear layers (MPS requirement)
                validation_labels = torch.zeros(
                    batch_size, label_dim, device=device, dtype=torch.float32
                )
                outputs = model(words, validation_labels)

                outputs_flat = outputs.view(batch_size, -1)

                # Ensure target_labels match output shape for loss
                if len(target_labels.shape) == 1:
                    target_labels = (
                        target_labels.unsqueeze(0)
                        if target_labels.shape[0] != batch_size
                        else target_labels
                    )
                elif target_labels.shape[0] != batch_size:
                    target_labels = target_labels.view(batch_size, -1)

                if target_labels.shape[1] != outputs_flat.shape[1]:
                    target_labels = target_labels.view(batch_size, -1)
                    if target_labels.shape[1] < outputs_flat.shape[1]:
                        padding = torch.zeros(
                            batch_size,
                            outputs_flat.shape[1] - target_labels.shape[1],
                            device=target_labels.device,
                            dtype=target_labels.dtype,
                        )
                        target_labels = torch.cat([target_labels, padding], dim=1)
                    elif target_labels.shape[1] > outputs_flat.shape[1]:
                        target_labels = target_labels[:, : outputs_flat.shape[1]]

                loss = criterion(outputs_flat, target_labels)
                val_loss += loss.item()

        avg_val_loss = val_loss / len(val_loader)
        val_losses.append(avg_val_loss)

        scheduler.step(avg_val_loss)

        # Save best model and check for improvement
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            epochs_without_improvement = 0
            torch.save(model.state_dict(), "models/best_root_predictor.pth")
        else:
            epochs_without_improvement += 1

        if (epoch + 1) % 10 == 0:
            console.print(
                f"[cyan]Epoch [{epoch+1}/{num_epochs}], Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}[/cyan]"
            )

        # Early stopping check
        if epochs_without_improvement >= early_stopping_patience:
            console.print(
                f"\n[yellow]Early stopping triggered after {epoch + 1} epochs. "
                f"No improvement in validation loss for {early_stopping_patience} epochs.[/yellow]"
            )
            console.print(f"[green]Best validation loss: {best_val_loss:.6f}[/green]")
            break

    return train_losses, val_losses


def plot_loss(
    training_losses: list[float],
    validation_losses: list[float],
    results_dir: str = "results",
) -> str | None:
    """
    Plot training and validation losses and save to file.

    Args:
        training_losses: List of training losses per epoch.
        validation_losses: List of validation losses per epoch.
        results_dir: Directory to save the plot (default: "results").

    Returns:
        Path to the saved plot file, or None if no plotting was performed.
    """
    if not training_losses or not validation_losses:
        return None

    # Create results directory if it doesn't exist
    os.makedirs(results_dir, exist_ok=True)

    # Show both the batches/epochs and the polynomial fit (i.e. trend line)
    z = np.polyfit(range(len(training_losses)), training_losses, 2)
    # p is a polynomial function that uses the calculated coefficients
    p = np.poly1d(z)

    plt.figure(figsize=(10, 6))

    plt.plot(training_losses, label="Training Loss", marker="o")
    plt.plot(
        range(len(training_losses)),
        p(range(len(training_losses))),
        color="red",
        linestyle="--",
    )

    plt.plot(validation_losses, label="Validation Loss", marker="s")
    plt.plot(
        range(len(validation_losses)),
        p(range(len(validation_losses))),
        color="green",
        linestyle="--",
    )
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Losses")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    # Save the figure to results directory with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    plot_filename = f"training_losses_{timestamp}.png"
    plot_path = os.path.join(results_dir, plot_filename)
    plt.savefig(plot_path, dpi=150)
    plt.close()  # Close the figure to free memory

    return plot_path


def print_loss(training_losses: list[float], validation_losses: list[float]) -> None:
    """
    Print training and validation loss results in a formatted table and save plot.

    Args:
        training_losses: List of training losses per epoch
        validation_losses: List of validation losses per epoch
    """
    # Calculate loss metrics
    final_train_loss = training_losses[-1] if training_losses else None
    final_val_loss = validation_losses[-1] if validation_losses else None
    best_val_loss = min(validation_losses) if validation_losses else None
    best_epoch = (
        validation_losses.index(best_val_loss) + 1
        if best_val_loss and validation_losses
        else None
    )

    # Create and display results table
    results_table = Table(
        title="Training Results", show_header=True, header_style="bold magenta"
    )
    results_table.add_column("Metric", style="cyan")
    results_table.add_column("Value", style="green")
    results_table.add_row(
        "Final training loss", f"{final_train_loss:.6f}" if final_train_loss else "N/A"
    )
    results_table.add_row(
        "Final validation loss", f"{final_val_loss:.6f}" if final_val_loss else "N/A"
    )
    results_table.add_row(
        "Best validation loss", f"{best_val_loss:.6f}" if best_val_loss else "N/A"
    )
    results_table.add_row("Best epoch", str(best_epoch) if best_epoch else "N/A")
    console.print("\n")
    console.print(results_table)
    console.print()

    # Plot training and validation losses
    plot_path = plot_loss(training_losses, validation_losses)
    if plot_path:
        console.print(f"\n[green]Training plot saved to '{plot_path}'[/green]")


def print_model(
    model: nn.Module,
    vocab_size: int,
    train_set_len: int,
    validation_set_len: int,
    test_set_len: int,
    batch_size: int,
    num_epochs: int,
    learning_rate: float,
    device: str,
) -> None:
    """
    Print model metadata including architecture, parameters, dataset info, and training configuration.

    Args:
        model: The trained model
        vocab_size: Size of the vocabulary/alphabet
        train_set_len: Number of training samples
        validation_set_len: Number of validation samples
        test_set_len: Number of test samples
        batch_size: Batch size used for training
        num_epochs: Number of training epochs
        learning_rate: Learning rate used for training
        device: Device used for training
    """
    # Output model metadata
    console.print("\n")
    console.print(
        Panel.fit("[bold cyan]MODEL METADATA[/bold cyan]", border_style="cyan")
    )

    # Model architecture
    arch_table = Table(
        title="Model Architecture", show_header=True, header_style="bold magenta"
    )
    arch_table.add_column("Parameter", style="cyan")
    arch_table.add_column("Value", style="green")
    arch_table.add_row("Max word length", str(model.max_word_len))
    arch_table.add_row("Character embedding dimension", str(model.char_dim))
    arch_table.add_row("Hidden dimension", str(model.hidden_dim))
    arch_table.add_row("Number of layers", str(model.num_layers))
    arch_table.add_row("Output characters", str(model.output_chars))
    arch_table.add_row("Alphabet size", str(model.alphabet_size))
    arch_table.add_row("Label dimension", str(model.label_dim))
    arch_table.add_row(
        "Dropout", str(model.dropout.p if hasattr(model.dropout, "p") else "N/A")
    )
    console.print(arch_table)

    # Model parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    params_table = Table(
        title="Model Parameters", show_header=True, header_style="bold magenta"
    )
    params_table.add_column("Parameter", style="cyan")
    params_table.add_column("Value", style="green")
    params_table.add_row("Total parameters", f"{total_params:,}")
    params_table.add_row("Trainable parameters", f"{trainable_params:,}")
    console.print("\n")
    console.print(params_table)

    # Dataset information
    dataset_table = Table(
        title="Dataset Information", show_header=True, header_style="bold magenta"
    )
    dataset_table.add_column("Parameter", style="cyan")
    dataset_table.add_column("Value", style="green")
    dataset_table.add_row("Alphabet size", str(vocab_size))
    dataset_table.add_row("Training samples", f"{train_set_len:,}")
    dataset_table.add_row("Validation samples", f"{validation_set_len:,}")
    dataset_table.add_row("Test samples", f"{test_set_len:,}")
    dataset_table.add_row("Batch size", str(batch_size))
    console.print("\n")
    console.print(dataset_table)

    # Training configuration
    config_table = Table(
        title="Training Configuration", show_header=True, header_style="bold magenta"
    )
    config_table.add_column("Parameter", style="cyan")
    config_table.add_column("Value", style="green")
    config_table.add_row("Number of epochs", str(num_epochs))
    config_table.add_row("Learning rate", str(learning_rate))
    config_table.add_row("Device", str(device))
    console.print("\n")
    console.print(config_table)


def print_info() -> None:
    """
    Print comprehensive help information about the Arabic Root Prediction Model and exit.
    """
    console.print(
        Panel.fit(
            "[bold cyan]Arabic Root Prediction Model[/bold cyan]",
            border_style="cyan",
        )
    )
    console.print()

    help_table = Table(
        title="Usage Information", show_header=True, header_style="bold magenta"
    )
    help_table.add_column("Option", style="cyan")
    help_table.add_column("Description", style="green")

    help_table.add_row(
        "--info",
        "Display this help information and exit (default behavior)",
    )
    help_table.add_row(
        "--retrain",
        "Force retraining even if a saved model exists at models/best_root_predictor.pth",
    )
    help_table.add_row(
        "--rebuild-data",
        "Force rebuilding the dataset from CSV even if data/mushaf_roots_dataset.parquet exists",
    )
    help_table.add_row("--help", "Display standard argparse help and exit")

    console.print(help_table)
    console.print()

    info_table = Table(
        title="Project Information", show_header=True, header_style="bold magenta"
    )
    info_table.add_column("Item", style="cyan")
    info_table.add_column("Description", style="green")

    info_table.add_row(
        "Purpose",
        "Train and evaluate a character-level bidirectional LSTM model to predict Arabic triliteral roots from words",
    )
    info_table.add_row(
        "Model Architecture",
        "Bidirectional LSTM with learned character embeddings, dropout, and early stopping",
    )
    info_table.add_row(
        "Dataset",
        "Al-Mus'haf Corpus Arabic standard tagset (filtered to 3-character roots)",
    )
    info_table.add_row(
        "Output",
        "Model metadata, training plots, evaluation metrics, and sample predictions",
    )
    info_table.add_row("Model Save Location", "models/best_root_predictor.pth")
    info_table.add_row("Data Cache Location", "data/mushaf_roots_dataset.parquet")

    console.print(info_table)
    console.print()

    console.print("[yellow]To run the model training/evaluation, use:[/yellow]")
    console.print("[green]  python main.py[/green]")
    console.print()
    console.print("[yellow]Or with options:[/yellow]")
    console.print("[green]  python main.py --retrain --rebuild-data[/green]")
    console.print()
