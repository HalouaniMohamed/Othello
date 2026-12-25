"""Players. Each one has a method choose(boards, player, moves) -> move.

`boards` is the list of all boards since the start, the current one last.
"""

import numpy as np
import torch

from .board import flipped_tiles, initial_board


def network_input(boards: list[np.ndarray], player: int, history: int) -> np.ndarray:
    """Return the last `history` boards: -1 is my tile, 1 is the opponent's.

    The sign must be the same in training and in a match. In the first version
    it was not: the networks learned with -1 for "me", and the match script
    gave them 1 for "me", so they played for the other side.

    At the start of a game there are not enough boards, so the initial board
    fills the gap.
    """
    recent = boards[-history:]
    padding = [initial_board()] * (history - len(recent))
    return np.stack(padding + recent) * -player


class RandomPlayer:
    """Plays any legal move. The weakest useful opponent."""

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def choose(self, boards, player, moves):
        return moves[self.rng.integers(len(moves))]


class GreedyPlayer:
    """Plays the move that captures the most tiles. A simple rule, no learning."""

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def choose(self, boards, player, moves):
        captures = [len(flipped_tiles(boards[-1], move, player)) for move in moves]
        best = [move for move, n in zip(moves, captures, strict=True) if n == max(captures)]
        return best[self.rng.integers(len(best))]


class NetworkPlayer:
    """Plays the legal move with the highest score.

    It also counts how often the network's first choice was legal, before the
    filter: this shows if the network learned the rules.
    """

    def __init__(self, network, wrong_sign: bool = False):
        self.network = network
        self.sign = -1 if wrong_sign else 1  # wrong_sign repeats the old bug, to measure it
        self.choices = 0
        self.legal_choices = 0

    @torch.no_grad()
    def choose(self, boards, player, moves):
        x = self.sign * torch.from_numpy(network_input(boards, player, self.network.history)).float()
        scores = self.network(x.unsqueeze(0)).reshape(8, 8).numpy()
        first_choice = divmod(int(scores.argmax()), 8)
        self.choices += 1
        self.legal_choices += first_choice in moves
        return max(moves, key=lambda move: scores[move])
