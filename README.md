# Neural networks that play Othello

[![CI](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)

Four small PyTorch networks learned to play Othello by copying human players. The project shows how to measure them, and how one wrong sign made them play for the opponent.

![A match between two of the networks](docs/match.gif)

## Results

400 games for each result. Each game starts with 4 random moves, and the players change colours every game. The margin is about ± 5 points.

| Network | Input | Wins against random | Wins against greedy | First choice is a legal move |
|---|---|---|---|---|
| `mlp_v1`: 3 linear layers, no activation | 1 board | 64 % | 62 % | 22 % |
| `lstm_v1`: 1 layer | last 5 boards | 65 % | 62 % | 31 % |
| `mlp_v2`: LeakyReLU, batch normalisation, dropout | 1 board | **74 %** | 54 % | **65 %** |
| `lstm_v2`: 2 layers | last 5 boards | 69 % | 53 % | 62 % |

"Random" plays any legal move. "Greedy" plays the move that captures the most tiles.

**What this shows:** the second versions know the rules much better, because an activation function lets a network learn more than linear relations. But they are not strong players: they win only about half of their games against a very simple rule.

## The bug that hid the real results

On each turn, the network must see the board from its own side. The networks were trained with -1 for "my tile", but the match script gave them +1 for "my tile". They were playing for the opponent. The code had no error message, only weak play.

One question showed it: how often is the network's first choice a legal move? For `mlp_v2` the answer was 16 %, much too low for a trained network.

| `mlp_v2` | Wrong sign | Right sign |
|---|---|---|
| First choice is legal | 16 % | 65 % |
| Wins against random | 42 % | 74 % |

A test now checks that this bug does not come back. To see the old behaviour: `python -m othello.evaluate --wrong-sign`.

## Run it

```bash
pip install -r requirements.txt
python -m othello mlp_v2 random      # one match, saved as games/match.gif
python -m othello.evaluate           # the results above, about 5 minutes
```

## Test it

```bash
pip install -r requirements-dev.txt
pytest
```

## Train

```bash
python -m othello.train mlp_v2 --dataset path/to/dataset
```

The dataset (8,399 games from eOthello, as HDF5 files) came from the course and is not in this repository. `data/` lists the games used for training, development and test. The training code is tested on small files with the same format.

## How it works

| File | Use |
|---|---|
| `othello/board.py` | The rules, checked against the known number of possible games |
| `othello/networks.py` | The networks |
| `othello/players.py`, `match.py` | Players, games and series of games |
| `othello/evaluate.py` | The results above |
| `othello/dataset.py`, `train.py` | Reading the games, training |
| `models/` | Weights of the last saved model of each version |

## Limits

- The saved networks were trained with the first code. That code had two more faults: a softmax applied twice (`v1` only), and training batches always in the same order. The new training code fixes them, but the networks have not been trained again, because the dataset is missing.
- The sign bug suggests that the first code also mixed up the winner and the loser when it chose which moves to copy. This cannot be confirmed without the dataset. The new code reads the colours from the first move of each game.
- The accuracy on the test games is unknown, for the same reason.

## Credits

Deep learning course of Meysam Shamsi, ENSIM, 2022-2023. The course supplied the [assignment](docs/course-assignment.pdf), the game rules, the dataset, and the first training and match scripts.

Reworked in December 2026 with the help of Claude. The commits show it.
