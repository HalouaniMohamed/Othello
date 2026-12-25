"""The rules of Othello.

A board is an 8x8 NumPy array: 0 is empty, BLACK is -1 and WHITE is 1.
Adapted from the course starter code (utile.py).
"""

import numpy as np

SIZE = 8
BLACK = -1
WHITE = 1

DIRECTIONS = [
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1), (0, 1),
    (1, -1), (1, 0), (1, 1),
]  # fmt: skip


def initial_board() -> np.ndarray:
    board = np.zeros((SIZE, SIZE), dtype=np.int8)
    board[3, 3] = board[4, 4] = WHITE
    board[3, 4] = board[4, 3] = BLACK
    return board


def flipped_tiles(board: np.ndarray, move: tuple[int, int], player: int) -> list[tuple[int, int]]:
    """Return the opponent tiles that `player` captures with this move."""
    captured = []
    for d_row, d_col in DIRECTIONS:
        line = []
        row, col = move[0] + d_row, move[1] + d_col
        while 0 <= row < SIZE and 0 <= col < SIZE and board[row, col] == -player:
            line.append((row, col))
            row, col = row + d_row, col + d_col
        # The line counts only if one of our own tiles closes it.
        if line and 0 <= row < SIZE and 0 <= col < SIZE and board[row, col] == player:
            captured += line
    return captured


def legal_moves(board: np.ndarray, player: int) -> list[tuple[int, int]]:
    """A move is legal if the cell is empty and it captures at least one tile."""
    return [
        (int(row), int(col))
        for row, col in np.argwhere(board == 0)
        if flipped_tiles(board, (row, col), player)
    ]


def play_move(board: np.ndarray, move: tuple[int, int], player: int) -> np.ndarray:
    """Return a new board. The board given as input does not change."""
    captured = flipped_tiles(board, move, player)
    if board[move] != 0 or not captured:
        raise ValueError(f"illegal move {move}")
    new_board = board.copy()
    new_board[move] = player
    for tile in captured:
        new_board[tile] = player
    return new_board
