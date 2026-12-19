Ultimate Tic-Tac-Toe

A Python implementation of Ultimate Tic-Tac-Toe with an AI opponent based on the Minimax algorithm.

This project was developed for a Game Theory course assignment. It includes a graphical interface built with Pygame and uses alpha-beta pruning to improve the AI's search efficiency.

Game Rules

The game consists of nine small 3×3 boards arranged in a larger 3×3 grid.

Players take turns placing X and O in empty cells.

Winning a small board claims the corresponding position on the larger board.

Each move determines which small board the opponent must play in next.

If that board is already won or full, the player can choose another available board.

The first player to claim three boards in a row, column, or diagonal wins.

AI Implementation

The AI uses Minimax with Negamax and alpha-beta pruning.

A few additional techniques are used to improve its performance:

Iterative Deepening: Gradually increases the search depth.

Transposition Table: Stores previously evaluated game states.

Move Ordering: Checks more promising moves first.

Heuristic Evaluation: Estimates the value of positions when the search reaches its depth limit.

The AI also has three difficulty levels with different search depths and time limits.

Features

Human vs AI

AI vs Human

AI vs AI

Human vs Human

Three AI difficulty levels

Visual indication of available boards and the last move
