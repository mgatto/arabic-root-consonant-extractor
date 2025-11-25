import torch.nn as nn


class RootsModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()

        # TODO add an embedding layer at the start?

        self.rnn = nn.RNN(
            input_size, hidden_size, batch_first=True
        )  # <-- adding batch_first=True made the output dimensions correct!
        self.h2o = nn.Linear(hidden_size, output_size)  # goes to output layer
        self.softmax = nn.LogSoftmax(
            dim=1
        )  # TODO log or regular softmax? nn.Softmax(dim=1)

    def forward(self, line_tensor):
        rnn_out, hidden = self.rnn(line_tensor)
        output = self.h2o(hidden[0])
        output = self.softmax(output)

        return output


"""ALT:

class CharacterMultiLabelModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_size, num_labels):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.rnn = nn.LSTM(embedding_dim, hidden_size, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(hidden_size * 2 if self.rnn.bidirectional else hidden_size, num_labels)

    def forward(self, x):
        x = self.embedding(x)
        x, _ = self.rnn(x)
        # Take the output of the last time step (or combine outputs if desired)
        x = x[:, -1, :]
        x = self.dropout(x)
        x = self.fc(x)
        return x
"""
