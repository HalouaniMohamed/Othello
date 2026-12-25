import numpy as np
import pytest

from othello.board import BLACK, WHITE, initial_board, legal_moves, play_move


def count_games(board, player, depth):
    if depth == 0:
        return 1
    moves = legal_moves(board, player)
    if not moves:
        return count_games(board, -player, depth - 1)
    return sum(count_games(play_move(board, m, player), -player, depth - 1) for m in moves)


@pytest.mark.parametrize("depth, expected", [(1, 4), (2, 12), (3, 56), (4, 244), (5, 1396)])
def test_number_of_possible_games(depth, expected):
    # These numbers are known for Othello. One wrong rule gives other numbers.
    assert count_games(initial_board(), BLACK, depth) == expected


def test_a_move_flips_the_tiles_between():
    board = play_move(initial_board(), (2, 3), BLACK)
    assert board[3, 3] == BLACK
    assert (board == BLACK).sum() == 4
    assert (board == WHITE).sum() == 1


def test_play_move_does_not_change_its_input():
    board = initial_board()
    play_move(board, (2, 3), BLACK)
    assert np.array_equal(board, initial_board())


def test_illegal_move_is_refused():
    with pytest.raises(ValueError):
        play_move(initial_board(), (0, 0), BLACK)
