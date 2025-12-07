import torch
import torch.nn as nn


class RootsGeneratorModel(nn.Module):
    """
    Character-level RNN model for predicting Arabic triliteral roots.

    Architecture:
    - Input: Character indices (batch_size, max_word_len)
    - Processing: Character embeddings -> LSTM -> Output projection
    - Output: 3 characters (root letters prediction)
    """

    def __init__(
        self,
        max_word_len: int = 8,
        char_dim: int = 64,
        hidden_dim: int = 128,
        num_layers: int = 2,
        output_chars: int = 3,
        alphabet_size: int = 41,  # 38 + 3 control tokens
        dropout: float = 0.5,
        label_dim: int = 114,
        padding_idx: int = 0,
    ) -> None:
        """
        Initialize the RootsGeneratorModel.

        Args:
            max_word_len: Maximum word length in the dataset.
            char_dim: Embedding dimension per character (64 is optimal for character-level models).
            hidden_dim: Hidden dimension of RNN.
            num_layers: Number of RNN layers.
            output_chars: Number of output characters (3 for stem).
            alphabet_size: Size of character vocabulary (includes control tokens).
            dropout: Dropout probability.
            label_dim: Dimension of one-hot label vector (alphabet_size * 3 for triliteral roots).
            padding_idx: Index of the <pad> token in the vocabulary.
        """
        super().__init__()

        self.max_word_len = max_word_len
        self.label_dim = label_dim
        self.char_dim = char_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.output_chars = output_chars
        self.alphabet_size = alphabet_size

        # Character embedding layer (learnable)
        # Maps character indices to embedding vectors
        self.char_embedding = nn.Embedding(
            num_embeddings=alphabet_size,
            embedding_dim=char_dim,
            padding_idx=padding_idx,
        )

        # Project label embeddings to match character embedding dimension
        # Labels are one-hot (label_dim = alphabet_size * 3), we'll project to char_dim for concatenation
        self.label_projection = nn.Linear(label_dim, char_dim)

        self.rnn = nn.LSTM(
            input_size=char_dim * 2,
            # char_dim for word + char_dim for label projection
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )

        # Output layers: predict 3 characters
        # Bidirectional LSTM outputs 2 * hidden_dim (forward + backward concatenated)
        self.output_projection = nn.Linear(2 * hidden_dim, alphabet_size * output_chars)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input word character indices of shape (batch_size, max_word_len).
            labels: One-hot label tensor of shape (batch_size, label_dim).

        Returns:
            Output tensor of shape (batch_size, 3, alphabet_size) containing logits
            for each of the 3 root characters.
        """
        batch_size, seq_len = x.shape

        # Convert character indices to embeddings
        # x shape: (batch_size, max_word_len) -> (batch_size, max_word_len, char_dim)
        char_embeddings = self.char_embedding(x)  # (batch_size, seq_len, char_dim)

        # Project labels to character embedding dimension
        # labels shape: (batch_size, label_dim) -> (batch_size, char_dim)
        label_proj = self.label_projection(labels)  # (batch_size, char_dim)

        # Expand label projection to match sequence length
        # (batch_size, char_dim) -> (batch_size, seq_len, char_dim)
        label_expanded = label_proj.unsqueeze(1).expand(-1, seq_len, -1)

        # Concatenate character embeddings with label projection
        # (batch_size, seq_len, char_dim) + (batch_size, seq_len, char_dim) -> (batch_size, seq_len, char_dim * 2)
        x_seq = torch.cat([char_embeddings, label_expanded], dim=2)

        # Pass through bidirectional RNN
        # Output shape: (batch_size, seq_len, 2 * hidden_dim) - forward and backward concatenated
        _, (hidden, _) = self.rnn(x_seq)

        # Use the last hidden state for prediction
        # For bidirectional LSTM, hidden shape is (num_layers * 2, batch_size, hidden_dim)
        # Concatenate forward and backward final hidden states from the last layer
        # Forward: hidden[-2] (second to last), Backward: hidden[-1] (last)
        forward_hidden = hidden[-2]  # (batch_size, hidden_dim) - forward direction
        backward_hidden = hidden[-1]  # (batch_size, hidden_dim) - backward direction
        final_hidden = torch.cat(
            [forward_hidden, backward_hidden], dim=1
        )  # (batch_size, 2 * hidden_dim)

        # Possibly try this: Use mean pooling of all RNN outputs
        # final_hidden = rnn_out.mean(dim=1)  # (batch_size, hidden_dim)

        # Apply dropout
        final_hidden = self.dropout(final_hidden)

        # Predict 3 characters only
        # Shape: (batch_size, alphabet_size * 3)
        output = self.output_projection(final_hidden)

        # Reshape to (batch_size, 3, alphabet_size) for easier interpretation
        output = output.view(batch_size, self.output_chars, self.alphabet_size)

        # Don't apply softmax here - BCEWithLogitsLoss expects logits, not probabilities
        # Softmax caused gradients to vanish and prevent learning LOL.

        return output
