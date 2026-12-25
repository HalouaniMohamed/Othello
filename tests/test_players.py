import numpy as np
import pytest

from othello.board import BLACK, WHITE, initial_board
from othello.match import play_game, play_series
from othello.networks import NETWORKS, load_network
from othello.players import GreedyPlayer, NetworkPlayer, RandomPlayer, network_input


def test_my_tiles_are_always_minus_one():
    board = initial_board()
    for player in (BLACK, WHITE):
        seen = network_input([board], player, history=1)[0]
        assert (seen[board == player] == -1).all()


def test_missing_history_is_filled_with_the_initial_board():
    boards = [initial_board(), np.ones((8, 8))]
    seen = network_input(boards, BLACK, history=5)
    assert seen.shape == (5, 8, 8)
    assert np.array_equal(seen[0], seen[3])
    assert (seen[4] == 1).all()


@pytest.mark.parametrize("name", NETWORKS)
def test_every_saved_network_finishes_a_game(name):
    game = play_game(NetworkPlayer(load_network(name)), RandomPlayer())
    assert game.moves[-2:] == [None, None]


@pytest.mark.parametrize("name", ["mlp_v2", "lstm_v2"])
def test_the_old_sign_bug_does_not_come_back(name):
    """With the right sign, the first choice is legal much more often."""
    rates = []
    for wrong_sign in (False, True):
        player = NetworkPlayer(load_network(name), wrong_sign)
        play_series(player, RandomPlayer(), games=20)
        rates.append(player.legal_choices / player.choices)
    assert rates[0] > 0.5
    assert rates[1] < 0.3


def test_greedy_beats_random():
    wins, _, losses = play_series(GreedyPlayer(), RandomPlayer(), games=200)
    assert wins > losses
