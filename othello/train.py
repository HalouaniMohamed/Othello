"""Train a network to copy the moves of the winners.

python -m othello.train mlp_v2 --dataset path/to/dataset
"""

import argparse
import copy
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .dataset import load_dataset
from .networks import NETWORKS


@torch.no_grad()
def accuracy(network: nn.Module, data: TensorDataset) -> float:
    """How often the network's first choice is the move of the human player."""
    network.eval()
    correct = sum((network(x).argmax(dim=1) == y).sum().item() for x, y in DataLoader(data, batch_size=1000))
    return correct / len(data)


def train(network, train_data, dev_data, epochs=50, patience=5, learning_rate=0.001) -> float:
    """Train, keep the best weights, and return their dev accuracy.

    `patience` is the number of epochs without progress before we stop.
    """
    loader = DataLoader(train_data, batch_size=1000, shuffle=True)
    optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate)
    loss_function = nn.CrossEntropyLoss()
    best_accuracy, best_weights, epochs_without_progress = -1.0, None, 0

    for epoch in range(1, epochs + 1):
        network.train()
        for x, y in loader:
            optimizer.zero_grad()
            loss_function(network(x), y).backward()
            optimizer.step()

        dev_accuracy = accuracy(network, dev_data)
        print(f"epoch {epoch}: dev accuracy {dev_accuracy:.1%}")
        if dev_accuracy > best_accuracy:
            best_accuracy, epochs_without_progress = dev_accuracy, 0
            best_weights = copy.deepcopy(network.state_dict())
        else:
            epochs_without_progress += 1
            if epochs_without_progress >= patience:
                break

    network.load_state_dict(best_weights)
    return best_accuracy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("network", choices=NETWORKS)
    parser.add_argument("--dataset", type=Path, required=True, help="folder with the .h5 files")
    parser.add_argument("--lists", type=Path, default=Path("data"), help="train.txt, dev.txt, test.txt")
    parser.add_argument("--output", type=Path, default=Path("models/new"))
    parser.add_argument("--epochs", type=int, default=50)
    args = parser.parse_args()

    torch.manual_seed(0)
    network = NETWORKS[args.network]()
    train_data, dev_data, test_data = (
        load_dataset(args.lists / f"{part}.txt", args.dataset, network.history)
        for part in ("train", "dev", "test")
    )
    train(network, train_data, dev_data, epochs=args.epochs)
    # The test games are used once, at the end: they chose nothing.
    print(f"test accuracy {accuracy(network, test_data):.1%}")

    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(network.state_dict(), args.output / f"{args.network}.pt")


if __name__ == "__main__":
    main()
