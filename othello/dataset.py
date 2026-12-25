"""Read the course dataset (one HDF5 file for each game).

The dataset is not in this repository. A game is an array (2, 60, 8, 8): the
60 boards before each move, then the 60 moves. Black plays the even moves.
"""

from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import TensorDataset

from .board import BLACK, WHITE, play_move
from .players import network_input


def normalise_colours(boards: np.ndarray, moves: np.ndarray) -> np.ndarray:
    """Return the boards with our convention: black is -1.

    Do not guess the convention of the file, read it: black plays first, so
    the tile that appears on the first move is black.
    """
    first_move = divmod(int(moves[0].argmax()), 8)
    black_in_file = boards[1][first_move]
    return boards * black_in_file * BLACK


def game_winner(boards: np.ndarray, moves: np.ndarray) -> int:
    """White plays the last of the 60 moves, then we count the tiles."""
    last_move = divmod(int(moves[-1].argmax()), 8)
    final = play_move(boards[-1], last_move, WHITE)
    # On a draw, the course code takes the moves of white. We keep this rule.
    return BLACK if final.sum(dtype=int) < 0 else WHITE


def game_samples(boards: np.ndarray, moves: np.ndarray, history: int):
    """Return the 30 positions and moves of the winner: we copy good players."""
    winner = game_winner(boards, moves)
    first_turn = 0 if winner == BLACK else 1
    turns = range(first_turn, 60, 2)
    x = np.stack([network_input(list(boards[: t + 1]), winner, history) for t in turns])
    y = moves[first_turn::2].reshape(30, 64).argmax(axis=1)
    return x, y


def load_dataset(file_list: Path, folder: Path, history: int) -> TensorDataset:
    names = Path(file_list).read_text().split()
    if not Path(folder).is_dir():
        raise SystemExit(f"Dataset folder not found: {folder}. See 'Train' in README.md.")
    xs, ys = [], []
    for name in names:
        with h5py.File(Path(folder) / name) as file:
            boards, moves = file[Path(name).stem][:].astype(np.int8)
        x, y = game_samples(normalise_colours(boards, moves), moves, history)
        xs.append(x)
        ys.append(y)
    return TensorDataset(
        torch.from_numpy(np.concatenate(xs)).float(), torch.from_numpy(np.concatenate(ys)).long()
    )
