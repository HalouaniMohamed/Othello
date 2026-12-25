"""The networks. Each one returns 64 scores, one for each cell of the board.

The input has the shape (batch, history, 8, 8), always seen by the player who
moves: -1 is my tile, 1 is the opponent's tile.

The scores are "logits": numbers before the softmax. nn.CrossEntropyLoss
applies the softmax itself, so a network that also applies one is wrong
(this was a bug in the first version).
"""

from pathlib import Path

import torch
from torch import nn

CELLS = 64


class LinearMLP(nn.Module):
    """First version, kept for comparison.

    There is no activation function between the layers, so the three layers
    are equal to one linear layer.
    """

    history = 1

    def __init__(self):
        super().__init__()
        self.lin1 = nn.Linear(CELLS, 128)
        self.lin2 = nn.Linear(128, 128)
        self.lin3 = nn.Linear(128, CELLS)

    def forward(self, x):
        return self.lin3(self.lin2(self.lin1(x.reshape(-1, CELLS))))


class MLP(nn.Module):
    """Second version: LeakyReLU makes the network non-linear."""

    history = 1

    def __init__(self):
        super().__init__()
        self.lin1 = nn.Linear(CELLS, 256)
        self.bn1 = nn.BatchNorm1d(256)
        self.lin2 = nn.Linear(256, 128)
        self.bn2 = nn.BatchNorm1d(128)
        self.lin3 = nn.Linear(128, CELLS)
        self.dropout = nn.Dropout(0.2)
        self.activation = nn.LeakyReLU()

    def forward(self, x):
        x = x.reshape(-1, CELLS)
        x = self.dropout(self.activation(self.bn1(self.lin1(x))))
        x = self.dropout(self.activation(self.bn2(self.lin2(x))))
        return self.lin3(x)


class LSTM(nn.Module):
    """Reads the last five boards, from the oldest to the newest."""

    history = 5

    def __init__(self, layers: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(
            CELLS, 128, num_layers=layers, dropout=0.2 if layers > 1 else 0.0, batch_first=True
        )
        self.hidden2output = nn.Linear(128, CELLS)

    def forward(self, x):
        output, _ = self.lstm(x.flatten(start_dim=2))
        return self.hidden2output(output[:, -1])


NETWORKS = {
    "mlp_v1": LinearMLP,
    "lstm_v1": lambda: LSTM(layers=1),
    "mlp_v2": MLP,
    "lstm_v2": lambda: LSTM(layers=2),
}

MODELS_DIR = Path(__file__).parent.parent / "models"


def load_network(name: str, folder: Path = MODELS_DIR) -> nn.Module:
    """Build the network and load its weights.

    The file holds only numbers (weights_only=True). A pickled model, as in
    the first version, can run any code when it is opened.
    """
    network = NETWORKS[name]()
    network.load_state_dict(torch.load(folder / f"{name}.pt", map_location="cpu", weights_only=True))
    return network.eval()
