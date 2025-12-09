
# Arabic Root Prediction Model

A deep learning model for predicting Arabic triliteral roots from words using a character-level bidirectional LSTM architecture. This project trains and evaluates a neural network model on the Al-Mus'haf Arabic Corpus dataset<sup>1</sup> to predict the three-letter root forms of Arabic words.

This modest experiment initially considered only non-weak triliterals for simplicity at an earlier stage. Subsequent expansions also processed triliteral root with geminated final literals which reduced F1 by only 1%. Encouraged by these results, the final stage then allowed weak triliterals through the dataset filter with an expected decline in F1, but with still impressive early results.

**Note:** The `CHANGELOG` file contains git commits from a parallel repository called "scratch".

## Features

- **Character-level bidirectional LSTM** with learned character embeddings
- **Early stopping** to prevent overfitting
- **Comprehensive evaluation metrics** including root-level exact match accuracy and character-level metrics
- **Rich console output** with formatted tables and visualizations
- **CUDA support** for GPU acceleration
- **MPS support** for GPU acceleration on MacOS
- **Docker containerization** for reproducible environments

## Model Architecture

The model uses a bidirectional LSTM with the following architecture:

**Input Processing:**

- **Character embeddings**: Learned embeddings with 64 dimensions per character
- **Character vocabulary**: ~38 Arabic characters + 3 control tokens (`<pad>`, `<unk>`, space) = ~41 total vocabulary size (space is used as an end of word marker)
- **Label encoding**: One-hot encoded root labels with dimension `vocab_size × 3` (for 3-character triliteral roots)
- **Label projection**: Linear layer that projects one-hot label vectors (vocab_size × 3) to match character embedding dimension (64)

**LSTM Architecture:**

- **Input concatenation**: Character embeddings (64 dim) + label projection (64 dim) = 128 dimensions per timestep
- **Bidirectional LSTM**: 2 layers, 192 hidden dimensions per direction
- **Dropout regularization**: 0.5
- **Output**: Concatenated forward and backward hidden states (2 × 192 = 384 dimensions)

**Output Layer:**

- Projects final hidden state to predict 3 characters
- Output shape: `(batch_size, 3, vocab_size)` logits for each root character position
- Uses `BCEWithLogitsLoss` for training (no softmax applied to logits)

## Building the Docker Container

To build the Docker image with CUDA 12.6.3 support:

```bash
docker build -t arabic-root-predictor .
```

The Dockerfile uses `mambaorg/micromamba:cuda12.6.3-ubuntu22.04` as the base image and includes:

- Python 3.11 environment
- All required dependencies from `environment.yml`
- PyTorch 2.9.0 with CUDA 12.6 support
- Pre-configured Arabic locale support

### Running the Docker Container

By default, the container shows help information:

```bash
docker run -it arabic-root-predictor
```

To run evaluation on the test dataset:

```bash
docker run -it arabic-root-predictor --roots
```

(mounting is optional: `-v $(pwd)/data:/app/data -v $(pwd)/models:/app/models -v $(pwd)/results:/app/results`)

To run training/evaluation:

```bash
docker run -it arabic-root-predictor --retrain
```

(mounting is optional: `-v $(pwd)/data:/app/data -v $(pwd)/models:/app/models -v $(pwd)/results:/app/results`)

NOTE: Neither the saved model file nor the serialized vocabulary files are included in the Docker image. By default, if these files are missing, the script will automatically rebuild the vocabulary and retrain the model.

<!--**Note:** Use volume mounts for `data/`, `models/`, and `results/` directories to persist data and outputs outside the container.-->

## Running it locally in Python

### Prerequisites

1. **Using conda/micromamba** (recommended):

   ```bash
   micromamba env create -f environment.yml
   micromamba activate roots-predictor
   ```

2. **Using pip**:

   ```bash
   pip install -r requirements.txt
   ```

   If you want CUDA support on a machine actually having CUDA, then also run:

   ```bash
   pip install torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 --index-url https://download.pytorch.org/whl/cu126
   ```

### Basic Usage

Show help information:

```bash
python main.py --info
```

Run evaluation on the test dataset (loads saved model if available):

```bash
python main.py --roots
```

Or simply (default behavior - loads saved model if available and runs evaluation, otherwise trains from scratch):

```bash
python main.py
```

Force retraining from scratch:

```bash
python main.py --retrain
```

Rebuild dataset from CSV (must be done after edits to `mushaf_data_provider.py`):

```bash
python main.py --rebuild-data
```

Combine options:

```bash
python main.py --retrain --rebuild-data
```

Note: many consoles do not properly handle right-to-left (RTL) text. Those which do sometimes will not join the Arabic letters and instead present them in their solitary, unconnected forms. This is due to the display engine in some console applications. Although it looks rather disjointed,
the Arabic characters are correct.

### Utility Scripts

#### `duplicates.py` - Dataset Split Analysis

The `duplicates.py` script analyzes the train/validation/test splits to identify duplicate words across sets. This is useful for detecting potential data leakage issues where the same word appears in multiple splits. This could occur if the filtering for duplicates uses the diacriticized form instead of the cleaned, normalized form without diacritics (*tashkeel*).

**Purpose:**

- Identifies words that appear in multiple dataset splits (train/val, train/test, val/test, or all three)
- Helps ensure proper data separation for model evaluation
- Provides detailed statistics about word distribution across splits

**Usage:**

```bash
python duplicates.py
```

**What it does:**

1. Loads the dataset from `data/mushaf_roots_dataset.parquet`
2. Creates the same train/validation/test splits as `main.py` (using the same random seed for reproducibility)
3. Analyzes the `normalized` column to find duplicate words across splits
4. Displays:
   - Count of unique words in each split
   - Words appearing in multiple splits (train/val, train/test, val/test, all three)
   - Detailed breakdown table showing which sets each duplicate word appears in
   - Summary statistics including percentage of words that are duplicates

**Note:** This script uses the same split configuration as `main.py` (80%/10%/10%) and the same random seed (2024) to ensure consistent results.

<!--### Command-Line Options

- `--info`: Display comprehensive help information and exit (default behavior in Docker)
- `--retrain`: Force retraining even if a saved model exists at `models/best_root_predictor.pth`
- `--rebuild-data`: Force rebuilding the dataset from CSV even if `data/mushaf_roots_dataset.parquet` exists
-->

## Configuration

You can change the model's hyperparameters by editing them after this line in `main.py`:

```python
if __name__ == "__main__":
```

These include the train/dev/test split, number of epochs, batch size, learning rate, and model architecture parameters. Future versions may accept a configuration file.

## Project Structure

The project is organized as follows:

```text
.
├── main.py                          # Main entry point for training and evaluation
├── roots_generator_model.py         # Neural network model definition (bidirectional LSTM)
├── mushaf_dataset.py                # PyTorch Dataset class for the Arabic corpus
├── mushaf_data_provider.py          # Data loading and preprocessing from CSV
├── arabic_char_vectorizer.py        # Character-level vectorization for Arabic text
├── arabic_embedding_vectorizer.py   # Character embedding vectorizer (alternative approach)
├── utils.py                         # Utility functions (training, evaluation, plotting)
├── duplicates.py                    # Script to analyze dataset splits for duplicates
├── environment.yml                  # Conda/mamba environment specification
├── requirements.txt                 # Pip requirements (for pip-only installations)
├── Dockerfile                       # Docker container configuration
├── CHANGELOG                        # Git commit history (from parallel "scratch" repo)
├── README.md                        # This file
│
├── data/                            # Dataset files
│   ├── Al-Mus'haf_Corpus_Arabic_standard_tagset.csv  # Source CSV dataset
│   ├── Al-Mus'haf_Corpus_Universal_tagset.xml        # Alternative XML format
│   ├── AlMushafcorpus.zip                            # Compressed source data
│   └── mushaf_roots_dataset.parquet                  # Preprocessed and cached dataset
│
├── models/                          # Trained model checkpoints
│   └── best_root_predictor.pth      # Saved model weights (created during training)
│
├── notebooks/                       # Jupyter notebooks for data explorations
│ 
└── results/                         # Training outputs and visualizations
    ├── training_losses*.png         # Training/validation loss plots
    ├── training_graph*.png          # Additional training visualizations
    └── run_*.txt                    # Training run logs
```

### Key Files

- **`main.py`**: Orchestrates data loading, model training, and evaluation. Handles command-line arguments and coordinates the training pipeline.
- **`roots_generator_model.py`**: Defines the `RootsGeneratorModel` class - a bidirectional LSTM architecture for predicting Arabic triliteral roots.
- **`mushaf_dataset.py`**: Implements the PyTorch `Dataset` interface for the Arabic corpus, handling character vectorization and label encoding.
- **`mushaf_data_provider.py`**: Loads and preprocesses the raw CSV data, filtering by root type and radical count, and saves to parquet format.
- **`arabic_char_vectorizer.py`**: Character-level vectorizer that converts Arabic text to integer indices with support for one-hot encoding.
- **`utils.py`**: Contains training loop, evaluation metrics, device setup, and visualization utilities.
- **`duplicates.py`**: Utility script to check for data leakage across train/validation/test splits.

### Additional Files

The `/notebooks` directory contains a Jupyter notebook for exploratory data analysis. It is large, and rather messy. YMMV.

### Default Hyperparameters

- **Train/Validation/Test Split**: 80%/10%/10% (random split with fixed seed for reproducibility)
- **Batch Size**: 16
- **Number of Epochs**: 100
- **Learning Rate**: 0.0015
- **Character Embedding Dimension**: 64
- **Hidden Dimension**: 192
- **Number of Layers**: 2
- **Dropout**: 0.5
- **Vocabulary Size**: ~41 (38 Arabic characters + 3 control tokens)
- **Label Dimension**: `vocab_size × 3` (~123 for triliteral roots)

## Output

The model generates several outputs:

- **Model Checkpoint**: `models/best_root_predictor.pth` (saved automatically during training)
- **Training Plot**: `results/training_losses_{timestamp}.png` (only when `--retrain` is used, e.g., `training_losses_20251203_172228.png`)
- **Console Output**:
  - Model metadata (architecture, parameters, dataset info)
  - Training results (if retrained)
  - Evaluation metrics on test set
  - Sample predictions table

## Dataset

The model uses the **Al-Mus'haf Corpus Arabic standard tagset**, filtered to:

- 3-character (triliteral) roots only
- Excludes roots marked with "#" (weak roots are included)
- Preprocessed and cached as `data/mushaf_roots_dataset.parquet`

<!--**Note:** The dataset includes both strong and weak triliteral roots. Only roots explicitly marked with "#" in the corpus are excluded.-->

### Citation

> 1. Imad Zeroual and Abdelhak Lakhouaja, "A new Quranic Corpus rich in morphosyntactical information", International Journal of Speech Technology (IJST), 2016, (DOI) 10.1007/s10772-016-9335-7.

## Requirements

- Python 3.11
- PyTorch 2.9.0 (with CUDA 12.6 support for GPU)
- See `environment.yml` or `requirements.txt` for full dependency list
