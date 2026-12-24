# Neural networks that play Othello

Two neural networks learn to choose the next Othello move from recorded games: a simple network (MLP) that sees the board, and an LSTM that sees the last five boards.

A deep learning course project. The course supplied the starter code: the game rules, the match script and the training scripts. The networks are in `networks_00000.py`.

## Files

| File | Use |
|---|---|
| `networks_00000.py` | The two networks |
| `training_MLP.py`, `training_LSTM.py` | Training |
| `game.py` | A match between two saved models, saved as a GIF |
| `utile.py` | Game rules |
| `save_models_MLP/`, `save_models_LSTM/` | Saved models |
| `games/` | Two recorded matches |

![A match between two models](games/game_0.gif)

## Run it

```bash
pip install -r requirements.txt
python training_MLP.py
```

The training needs the course dataset in `../dataset/`, which is not in this repository.

## Known limits

- The MLP has no activation function between its layers, so it can learn only linear relations. The next step is to add ReLU and train again.
- The accuracy of the models was not recorded.
