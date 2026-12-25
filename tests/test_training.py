"""The course dataset is not here, so these tests build small files with the same format."""

import h5py
import numpy as np
import pytest
import torch

from othello.board import BLACK, WHITE, legal_moves
from othello.dataset import game_samples, load_dataset
from othello.match import play_game
from othello.networks import MLP
from othello.players import RandomPlayer
from othello.train import train


@pytest.fixture(scope="module")
def full_game():
    """A game of exactly 60 moves with no pass, like all games of the dataset."""
    for seed in range(2000):
        game = play_game(RandomPlayer(seed), RandomPlayer(seed + 10_000))
        if len(game.moves) == 62 and None not in game.moves[:60] and game.winner:
            moves = np.zeros((60, 8, 8), dtype=np.int8)
            for i, move in enumerate(game.moves[:60]):
                moves[i][move] = 1
            return np.stack(game.boards[:60]), moves, game.winner
    raise AssertionError("no full game found")


@pytest.mark.parametrize("black_in_file", [BLACK, WHITE])
def test_we_learn_from_the_winner_with_both_colour_conventions(full_game, tmp_path, black_in_file):
    boards, moves, winner = full_game
    data = np.stack([boards * black_in_file * BLACK, moves])
    with h5py.File(tmp_path / "42.h5", "w") as file:
        file["42"] = data
    (tmp_path / "list.txt").write_text("42.h5\n")

    dataset = load_dataset(tmp_path / "list.txt", tmp_path, history=1)

    assert len(dataset) == 30
    first_turn = 0 if winner == BLACK else 1
    assert dataset[0][1] == moves[first_turn].argmax()
    for x, y in dataset:
        # "I" am -1 in the input, so the move must be legal for player -1.
        assert divmod(int(y), 8) in legal_moves(x[0].numpy(), -1)


def test_training_can_learn_one_game_by_heart(full_game):
    boards, moves, _ = full_game
    x, y = game_samples(boards, moves, history=1)
    data = torch.utils.data.TensorDataset(torch.from_numpy(x).float(), torch.from_numpy(y))
    torch.manual_seed(0)
    assert train(MLP(), data, data, epochs=150, patience=150) > 0.9
