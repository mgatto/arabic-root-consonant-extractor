import torch.nn as nn


class RootsLSTMModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_size, num_labels, padding_idx):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=padding_idx, norm_type=2, max_norm=1
        )
        self.rnn = nn.LSTM(
            embedding_dim, hidden_size, batch_first=True, bidirectional=True
        )
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(
            hidden_size * 2 if self.rnn.bidirectional else hidden_size, num_labels
        )

    def forward(self, x):
        x = self.embedding(x)
        x, _ = self.rnn(x)
        # Take the output of the last time step (or combine outputs if desired)
        x = x[:, -1, :]
        x = self.dropout(x)
        x = self.fc(x)

        return x
