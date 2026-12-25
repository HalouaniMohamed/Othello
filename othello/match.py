"""Play one game between two players."""

from dataclasses import dataclass

import numpy as np

from .board import BLACK, WHITE, initial_board, legal_moves, play_move


@dataclass
class Game:
    boards: list[np.ndarray]
    moves: list[tuple[int, int] | None]  # None is a pass

    @property
    def winner(self) -> int:
        """BLACK, WHITE, or 0 for a draw."""
        return int(np.sign(self.boards[-1].sum(dtype=int)))


def play_game(black, white, random_moves: int = 0, rng: np.random.Generator | None = None) -> Game:
    """Play until neither player can move.

    The first `random_moves` moves are random. Two networks always play the
    same game from the same start, so this is how we get different games.
    """
    boards, moves = [initial_board()], []
    player, passes = BLACK, 0
    while passes < 2:
        legal = legal_moves(boards[-1], player)
        if not legal:
            moves.append(None)
            passes += 1
            boards.append(boards[-1])
        else:
            passes = 0
            if len(moves) < random_moves:
                move = legal[rng.integers(len(legal))]
            else:
                move = (black if player == BLACK else white).choose(boards, player, legal)
            moves.append(move)
            boards.append(play_move(boards[-1], move, player))
        player = -player
    return Game(boards, moves)


def play_series(first, second, games: int, random_moves: int = 4, seed: int = 0) -> tuple[int, int, int]:
    """Return (wins, draws, losses) for `first`.

    The games go in pairs: the same opening is played twice, and the players
    change colours, so that nobody has a lucky opening.
    """
    wins = draws = losses = 0
    for i in range(games):
        rng = np.random.default_rng([seed, i // 2])
        first_colour = BLACK if i % 2 == 0 else WHITE
        black, white = (first, second) if first_colour == BLACK else (second, first)
        winner = play_game(black, white, random_moves, rng).winner
        wins += winner == first_colour
        draws += winner == 0
        losses += winner == -first_colour
    return wins, draws, losses
