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
        )  # TODO log or regular softmax? nn.Softmax(dim=1) No, then the loss stays almost literally constant.

    def forward(self, line_tensor):
        _, hidden = self.rnn(line_tensor)
        output = self.h2o(hidden[0])
        output = self.softmax(output)

        return output
