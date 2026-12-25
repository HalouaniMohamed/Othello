"""Play one match and save it as a GIF.

python -m othello mlp_v2 random
"""

import argparse
from pathlib import Path

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np

from .board import BLACK, WHITE
from .match import Game, play_game
from .networks import NETWORKS, load_network
from .players import GreedyPlayer, NetworkPlayer, RandomPlayer


def make_player(name: str, seed: int):
    if name == "random":
        return RandomPlayer(seed)
    if name == "greedy":
        return GreedyPlayer(seed)
    return NetworkPlayer(load_network(name))


def save_gif(game: Game, title: str, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(4, 4.4))

    def draw(turn: int):
        board = game.boards[turn]
        axis.clear()
        axis.set(xlim=(0, 8), ylim=(8, 0), xticks=range(9), yticks=range(9), aspect="equal")
        axis.set_facecolor("#2e7d4f")
        axis.grid(color="black", linewidth=0.8)
        axis.tick_params(length=0, labelbottom=False, labelleft=False)
        for row, col in np.argwhere(board != 0):
            colour = "black" if board[row, col] == BLACK else "white"
            axis.add_patch(plt.Circle((col + 0.5, row + 0.5), 0.4, color=colour))
        score = f"{(board == BLACK).sum()} - {(board == WHITE).sum()}"
        axis.set_title(f"{title}\n{score}", fontsize=10)

    frames = list(range(len(game.boards))) + [len(game.boards) - 1] * 6
    path.parent.mkdir(parents=True, exist_ok=True)
    animation.FuncAnimation(figure, draw, frames=frames).save(path, writer="pillow", fps=2)
    plt.close(figure)


def main() -> None:
    choices = [*NETWORKS, "random", "greedy"]
    parser = argparse.ArgumentParser(prog="python -m othello", description=__doc__)
    parser.add_argument("black", choices=choices)
    parser.add_argument("white", choices=choices)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gif", type=Path, default=Path("games/match.gif"))
    args = parser.parse_args()

    game = play_game(make_player(args.black, args.seed), make_player(args.white, args.seed + 1))
    winner = {BLACK: f"black ({args.black})", WHITE: f"white ({args.white})", 0: "nobody, a draw"}
    print("Winner:", winner[game.winner])
    save_gif(game, f"{args.black} (black) - {args.white} (white)", args.gif)
    print("Saved:", args.gif)


if __name__ == "__main__":
    main()
