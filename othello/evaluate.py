"""Measure the saved networks by playing games. No dataset is needed.

python -m othello.evaluate
"""

import argparse

import torch

from .match import play_series
from .networks import NETWORKS, load_network
from .players import GreedyPlayer, NetworkPlayer, RandomPlayer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=400, help="games for each pair")
    parser.add_argument("--wrong-sign", action="store_true", help="repeat the bug of the first version")
    args = parser.parse_args()
    torch.set_num_threads(1)  # small networks are faster on one thread

    players = {name: NetworkPlayer(load_network(name), args.wrong_sign) for name in NETWORKS}
    opponents = {"random": RandomPlayer(seed=1), "greedy": GreedyPlayer(seed=1)} | players

    print(f"{args.games} games for each pair. Wins / draws / losses of the player on the left.\n")
    for name, player in players.items():
        del opponents[name]  # each pair of networks plays one series only
        for other_name, other in opponents.items():
            wins, draws, losses = play_series(player, other, args.games)
            print(
                f"{name:8} vs {other_name:8} {wins:5} / {draws:3} / {losses:5}   {wins / args.games:.1%}",
                flush=True,
            )
    print("\nFirst choice of the network is a legal move:")
    for name, player in players.items():
        print(f"{name:8} {player.legal_choices / player.choices:.1%}")


if __name__ == "__main__":
    main()
