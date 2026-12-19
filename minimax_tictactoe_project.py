#!/usr/bin/env python3
"""
Ultimate Tic-Tac-Toe — minimax with alpha-beta pruning
=======================================================

Rules (the variant from the project statement):

  * The board is a 3x3 grid of small 3x3 boards (81 cells in total).
  * X moves first; players alternate.
  * Winning a small board claims the corresponding cell of the large
    (macro) board.
  * The next player must play in the small board whose index equals the
    cell index of the previous move.
  * If that board is already won or completely full, the next player may
    play anywhere.
  * Three claimed boards in a row wins the game; if no legal moves remain
    the game is a draw.

The AI is a negamax search with alpha-beta pruning, iterative deepening,
a transposition table, move ordering, and a heuristic evaluation function
for depth-limited positions.

Run:
    python ultimate_ttt.py              # play in a pygame window
    python ultimate_ttt.py --self-test  # quick sanity checks (no pygame)
"""

from __future__ import annotations

import argparse
import time
from typing import Dict, List, Optional, Tuple

try:                      # pygame is only needed for the GUI
    import pygame
except ImportError:       # pragma: no cover
    pygame = None


# ---------------------------------------------------------------------------
# Constants and pre-computed lookup tables
# ---------------------------------------------------------------------------

EMPTY, X, O = 0, 1, 2
DRAW = 3

FULL_MASK = 0x1FF          # a completely filled 3x3 board (9 bits)
NUM_BOARDS = 9
BOARD_CELLS = 9


def _build_win_masks() -> Tuple[int, ...]:
    """Return the 8 winning lines of a 3x3 grid, each encoded as a 9-bit mask."""
    masks = []
    for r in range(3):                                       # rows
        masks.append(sum(1 << (3 * r + c) for c in range(3)))
    for c in range(3):                                       # columns
        masks.append(sum(1 << (3 * r + c) for r in range(3)))
    masks.append(sum(1 << (3 * i + i) for i in range(3)))     # main diagonal
    masks.append(sum(1 << (3 * i + (2 - i)) for i in range(3)))  # anti-diagonal
    return tuple(masks)


WIN_MASKS = _build_win_masks()
# WIN_TABLE[m] is True iff the 9-bit mask m contains a winning line.
WIN_TABLE = tuple(any((mask & w) == w for w in WIN_MASKS) for mask in range(512))
# POPCOUNT[m] = number of set bits in the 9-bit mask m.
POPCOUNT = tuple(bin(mask).count("1") for mask in range(512))


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
#
# A game state is a 6-tuple:
#
#   (x_boards, o_boards, macro_x, macro_o, next_board, player)
#
# x_boards / o_boards : tuples of nine 9-bit masks (one per small board)
# macro_x / macro_o   : 9-bit masks of the small boards claimed by X / O
# next_board          : 0..8, or -1 when the player may play anywhere
# player              : X or O (the side to move)
#
# Bit c of a board mask is 1 when cell c of that board is occupied.
# Board and cell indices are row-major: 0 1 2 / 3 4 5 / 6 7 8.

State = Tuple[Tuple[int, ...], Tuple[int, ...], int, int, int, int]


def initial_state() -> State:
    """The empty starting position: X to move, free choice of board."""
    return ((0,) * NUM_BOARDS, (0,) * NUM_BOARDS, 0, 0, -1, X)


def legal_moves(state: State) -> List[Tuple[int, int]]:
    """Return every legal (board, cell) move for the side to move."""
    x_boards, o_boards, macro_x, macro_o, next_board, _ = state
    claimed = macro_x | macro_o

    # The next board is forced unless it is closed (won or full).
    if (next_board >= 0
            and not (claimed >> next_board) & 1
            and (x_boards[next_board] | o_boards[next_board]) != FULL_MASK):
        boards = (next_board,)
    else:
        boards = range(NUM_BOARDS)

    moves: List[Tuple[int, int]] = []
    for b in boards:
        if (claimed >> b) & 1:            # board already won
            continue
        occupied = x_boards[b] | o_boards[b]
        if occupied == FULL_MASK:         # board full (drawn)
            continue
        free = ~occupied & FULL_MASK
        while free:
            bit = free & -free
            moves.append((b, bit.bit_length() - 1))
            free ^= bit
    return moves


def apply_move(state: State, move: Tuple[int, int]) -> State:
    """Return the state obtained by playing `move` = (board, cell)."""
    x_boards, o_boards, macro_x, macro_o, _, player = state
    b, c = move
    bit = 1 << c
    x_boards = list(x_boards)
    o_boards = list(o_boards)

    if player == X:
        x_boards[b] |= bit
        if not (macro_x >> b) & 1 and WIN_TABLE[x_boards[b]]:
            macro_x |= 1 << b
    else:
        o_boards[b] |= bit
        if not (macro_o >> b) & 1 and WIN_TABLE[o_boards[b]]:
            macro_o |= 1 << b

    # The next player must play in small board #c — unless that board is
    # already won or full, in which case the move is free.
    nxt = c
    if ((macro_x | macro_o) >> nxt) & 1 or (x_boards[nxt] | o_boards[nxt]) == FULL_MASK:
        nxt = -1

    return (tuple(x_boards), tuple(o_boards), macro_x, macro_o, nxt, 3 - player)


def game_result(state: State) -> Optional[int]:
    """Return X / O / DRAW, or None if the game is still in progress."""
    _, _, macro_x, macro_o, _, _ = state
    if WIN_TABLE[macro_x]:
        return X
    if WIN_TABLE[macro_o]:
        return O
    if not legal_moves(state):
        return DRAW
    return None


# ---------------------------------------------------------------------------
# Evaluation function (static heuristic, from X's point of view)
# ---------------------------------------------------------------------------

# A line with one mark is worth a little; a line with two marks (an open
# threat) is worth much more.  Index 3 exists only for safety.
SMALL_LINE_WEIGHT = (0, 2, 10, 50)
MACRO_LINE_WEIGHT = (0, 20, 300, 5000)

# Positional value of a cell inside a small board: centre 4, corners 3, edges 2.
CELL_WEIGHT = (3, 2, 3,
               2, 4, 2,
               3, 2, 3)

# Same idea for the position of a small board on the macro board.
BOARD_WEIGHT = (2, 1, 2,
                1, 3, 1,
                2, 1, 2)


def evaluate(state: State) -> int:
    """Static evaluation of `state`, positive = better for X."""
    x_boards, o_boards, macro_x, macro_o, _, _ = state
    score = 0
    claimed = macro_x | macro_o

    for b in range(NUM_BOARDS):
        if (claimed >> b) & 1:        # claimed boards are scored at macro level
            continue
        xb, ob = x_boards[b], o_boards[b]

        # small positional bonus
        for c in range(BOARD_CELLS):
            bit = 1 << c
            if xb & bit:
                score += CELL_WEIGHT[c]
            elif ob & bit:
                score -= CELL_WEIGHT[c]

        # lines inside this small board
        for w in WIN_MASKS:
            x = POPCOUNT[xb & w]
            o = POPCOUNT[ob & w]
            if x and o:               # blocked line — useless for both players
                continue
            score += SMALL_LINE_WEIGHT[x] - SMALL_LINE_WEIGHT[o]

    # lines on the macro board
    for w in WIN_MASKS:
        x = POPCOUNT[macro_x & w]
        o = POPCOUNT[macro_o & w]
        if x and o:
            continue
        score += MACRO_LINE_WEIGHT[x] - MACRO_LINE_WEIGHT[o]

    return score


# ---------------------------------------------------------------------------
# Minimax AI: negamax + alpha-beta + iterative deepening + transposition table
# ---------------------------------------------------------------------------

MATE = 1_000_000
INF = 10 ** 9

TT_EXACT, TT_LOWER, TT_UPPER = 0, 1, 2


class _SearchTimeout(Exception):
    """Internal signal: the time budget for this move has run out."""


class MinimaxAI:
    """A depth-limited negamax searcher with alpha-beta pruning."""

    def __init__(self, max_depth: int = 6, time_limit: float = 1.0):
        self.max_depth = max_depth
        self.time_limit = time_limit
        self.nodes = 0
        self.deadline = 0.0
        # state -> (depth, value, flag, best_move)
        self.tt: Dict[State, Tuple[int, int, int, Optional[Tuple[int, int]]]] = {}

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------
    def choose_move(self, state: State) -> Optional[Tuple[int, int]]:
        moves = legal_moves(state)
        if not moves:
            return None
        if len(moves) == 1:
            return moves[0]

        self.nodes = 0
        self.tt = {}
        self.deadline = time.time() + self.time_limit

        best_move = moves[0]
        for depth in range(1, self.max_depth + 1):
            try:
                move, score = self._search_root(state, depth)
            except _SearchTimeout:
                break
            if move is not None:
                best_move = move
            if abs(score) >= MATE - 1000:        # forced win / loss found
                break
            if time.time() >= self.deadline:
                break
        return best_move

    # ------------------------------------------------------------------
    # Root search (keeps the best move)
    # ------------------------------------------------------------------
    def _search_root(self, state: State, depth: int):
        alpha, beta = -INF, INF
        best_move = None
        moves = legal_moves(state)
        for move in self._ordered_moves(state, moves, None):
            child = apply_move(state, move)
            score = -self._negamax(child, depth - 1, -beta, -alpha, 1)
            if score > alpha:
                alpha = score
                best_move = move
        return best_move, alpha

    # ------------------------------------------------------------------
    # Negamax with alpha-beta pruning
    # ------------------------------------------------------------------
    def _negamax(self, state: State, depth: int, alpha: int, beta: int, ply: int) -> int:
        self.nodes += 1
        if (self.nodes & 0x3FF) == 0 and time.time() > self.deadline:
            raise _SearchTimeout

        # Terminal: the previous player has just won the game.
        if WIN_TABLE[state[2]] or WIN_TABLE[state[3]]:
            return -(MATE - ply)

        # Transposition-table lookup.
        entry = self.tt.get(state)
        tt_move = None
        if entry is not None:
            e_depth, e_value, e_flag, tt_move = entry
            if e_depth >= depth:
                if e_flag == TT_EXACT:
                    return e_value
                if e_flag == TT_LOWER and e_value >= beta:
                    return e_value
                if e_flag == TT_UPPER and e_value <= alpha:
                    return e_value

        moves = legal_moves(state)
        if not moves:                       # no legal moves -> draw
            return 0
        if depth == 0:                      # depth limit -> static evaluation
            value = evaluate(state)
            return value if state[5] == X else -value

        alpha_original = alpha
        best_move = None
        for move in self._ordered_moves(state, moves, tt_move):
            child = apply_move(state, move)
            score = -self._negamax(child, depth - 1, -beta, -alpha, ply + 1)
            if score > alpha:
                alpha = score
                best_move = move
                if alpha >= beta:           # beta cutoff
                    break

        if alpha <= alpha_original:
            flag = TT_UPPER
        elif alpha >= beta:
            flag = TT_LOWER
        else:
            flag = TT_EXACT
        self.tt[state] = (depth, alpha, flag, best_move)
        return alpha

    # ------------------------------------------------------------------
    # Move ordering: winning moves first, then blocks, then central cells
    # ------------------------------------------------------------------
    def _ordered_moves(self, state: State, moves: List[Tuple[int, int]], tt_move):
        if len(moves) <= 1:
            return moves

        x_boards, o_boards, _, _, _, player = state
        scored = []
        for move in moves:
            if move == tt_move:             # the transposition table's best try
                scored.append((INF, move))
                continue
            b, c = move
            bit = 1 << c
            own = x_boards[b] if player == X else o_boards[b]
            opp = o_boards[b] if player == X else x_boards[b]
            priority = 0
            if WIN_TABLE[own | bit]:        # this move wins the small board
                priority += 10_000
            if WIN_TABLE[opp | bit]:        # this move blocks the opponent's win
                priority += 5_000
            priority += CELL_WEIGHT[c] * 4 + BOARD_WEIGHT[b]
            scored.append((priority, move))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [move for _, move in scored]


# ---------------------------------------------------------------------------
# Pygame user interface
# ---------------------------------------------------------------------------

CELL = 62
SMALL = CELL * 3            # 186 px
GAP = 10
MARGIN = 20
TOP_BAR = 70
BOARD_TOP = TOP_BAR

WIDTH = MARGIN * 2 + SMALL * 3 + GAP * 2       # 618
BOARD_BOTTOM = BOARD_TOP + SMALL * 3 + GAP * 2  # 648
HEIGHT = BOARD_BOTTOM + 100                     # 748

BG_COLOR = (240, 240, 234)
BOARD_COLOR = (255, 255, 255)
ALLOWED_COLOR = (255, 247, 190)
LINE_COLOR = (70, 70, 70)
X_COLOR = (30, 110, 220)
O_COLOR = (220, 60, 60)
TEXT_COLOR = (30, 30, 30)
BUTTON_COLOR = (222, 222, 212)
BUTTON_HOVER_COLOR = (200, 200, 190)
LAST_MOVE_COLOR = (60, 180, 90)


def _board_rect(b: int):
    """The pygame.Rect of small board `b` (0..8, row-major)."""
    r, c = divmod(b, 3)
    return pygame.Rect(MARGIN + c * (SMALL + GAP),
                       BOARD_TOP + r * (SMALL + GAP),
                       SMALL, SMALL)


def _cell_rect(b: int, c: int):
    """The pygame.Rect of cell `c` (0..8) inside small board `b`."""
    r, col = divmod(c, 3)
    br = _board_rect(b)
    return pygame.Rect(br.x + col * CELL, br.y + r * CELL, CELL, CELL)


def _button_rects():
    y = BOARD_BOTTOM + 12
    return {
        "new": pygame.Rect(MARGIN, y, 160, 34),
        "mode": pygame.Rect(MARGIN + 172, y, 260, 34),
        "level": pygame.Rect(MARGIN + 444, y, 154, 34),
    }


def _cell_at(pos):
    """Return the (board, cell) under the mouse position, or None."""
    for b in range(9):
        if _board_rect(b).collidepoint(pos):
            for c in range(9):
                if _cell_rect(b, c).collidepoint(pos):
                    return b, c
    return None


def _draw_x(surface, centre, half, colour, width):
    cx, cy = centre
    pygame.draw.line(surface, colour, (cx - half, cy - half), (cx + half, cy + half), width)
    pygame.draw.line(surface, colour, (cx - half, cy + half), (cx + half, cy - half), width)


def _draw_o(surface, centre, radius, colour, width):
    pygame.draw.circle(surface, colour, centre, radius, width)


def _draw_button(screen, font, rect, text, mouse_pos):
    colour = BUTTON_HOVER_COLOR if rect.collidepoint(mouse_pos) else BUTTON_COLOR
    pygame.draw.rect(screen, colour, rect, border_radius=8)
    pygame.draw.rect(screen, LINE_COLOR, rect, 1, border_radius=8)
    label = font.render(text, True, TEXT_COLOR)
    screen.blit(label, label.get_rect(center=rect.center))


def _draw_game(screen, fonts, state, last_move, message, allowed,
               mode_label, level_label, buttons, mouse_pos, stats_text=""):
    screen.fill(BG_COLOR)
    screen.blit(fonts["big"].render(message, True, TEXT_COLOR), (MARGIN, 22))

    x_boards, o_boards, macro_x, macro_o, _, _ = state

    for b in range(9):
        rect = _board_rect(b)
        pygame.draw.rect(screen, ALLOWED_COLOR if b in allowed else BOARD_COLOR, rect)
        pygame.draw.rect(screen, LINE_COLOR, rect, 2)

        for i in (1, 2):
            x = rect.x + i * CELL
            y = rect.y + i * CELL
            pygame.draw.line(screen, LINE_COLOR, (x, rect.y), (x, rect.y + SMALL), 1)
            pygame.draw.line(screen, LINE_COLOR, (rect.x, y), (rect.x + SMALL, y), 1)

        # A won board is tinted and gets a large symbol.
        if (macro_x >> b) & 1 or (macro_o >> b) & 1:
            won_by = X if (macro_x >> b) & 1 else O
            colour = X_COLOR if won_by == X else O_COLOR
            tint = pygame.Surface((SMALL, SMALL), pygame.SRCALPHA)
            tint.fill((*colour, 55))
            screen.blit(tint, rect.topleft)
            if won_by == X:
                _draw_x(screen, rect.center, SMALL // 3, X_COLOR, 12)
            else:
                _draw_o(screen, rect.center, SMALL // 3, O_COLOR, 12)
            continue

        for c in range(9):
            bit = 1 << c
            if x_boards[b] & bit:
                _draw_x(screen, _cell_rect(b, c).center, CELL // 4, X_COLOR, 6)
            elif o_boards[b] & bit:
                _draw_o(screen, _cell_rect(b, c).center, CELL // 4 - 3, O_COLOR, 6)

    if last_move is not None:
        b, c = last_move
        pygame.draw.rect(screen, LAST_MOVE_COLOR,
                         _cell_rect(b, c).inflate(-8, -8), 3)

    _draw_button(screen, fonts["med"], buttons["new"], "New game [N]", mouse_pos)
    _draw_button(screen, fonts["med"], buttons["mode"], f"Mode: {mode_label} [M]", mouse_pos)
    _draw_button(screen, fonts["med"], buttons["level"], f"Level: {level_label} [L]", mouse_pos)

    hint = fonts["small"].render(
        "Yellow boards = playable.   N new game   M mode   L level   Esc quit",
        True, (90, 90, 90))
    screen.blit(hint, (MARGIN, BOARD_BOTTOM + 58))

    if stats_text:
        st = fonts["small"].render(stats_text, True, (90, 90, 90))
        screen.blit(st, (WIDTH - MARGIN - st.get_width(), BOARD_BOTTOM + 58))


def _status_text(state, mode, result):
    if result == X:
        return "X wins the game!"
    if result == O:
        return "O wins the game!"
    if result == DRAW:
        return "Draw — no legal moves left"
    player = state[5]
    symbol = "X" if player == X else "O"
    if _is_ai_turn(state, mode):
        return f"AI ({symbol}) is thinking ..."
    return f"{symbol} to move — click a highlighted cell"


def _is_ai_turn(state, mode):
    player = state[5]
    if mode == "Human vs AI":
        return player == O
    if mode == "AI vs Human":
        return player == X
    if mode == "AI vs AI":
        return True
    return False


def run_gui():
    if pygame is None:
        print("pygame is not installed.  Install it with:  pip install pygame")
        print("You can still run the logic checks with:  python ultimate_ttt.py --self-test")
        return

    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Ultimate Tic-Tac-Toe — Minimax + Alpha-Beta")
    clock = pygame.time.Clock()

    fonts = {
        "big": pygame.font.Font(None, 36),
        "med": pygame.font.Font(None, 24),
        "small": pygame.font.Font(None, 18),
    }
    buttons = _button_rects()

    modes = ["Human vs AI", "AI vs Human", "AI vs AI", "Human vs Human"]
    levels = [("Easy", 2, 0.2), ("Normal", 4, 0.6), ("Hard", 8, 1.5)]

    mode_idx = 0
    level_idx = 1
    state = initial_state()
    last_move = None
    stats_text = ""
    ai = MinimaxAI(max_depth=levels[level_idx][1], time_limit=levels[level_idx][2])

    running = True
    while running:
        mouse_pos = pygame.mouse.get_pos()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_n:
                    state, last_move, stats_text = initial_state(), None, ""
                elif event.key == pygame.K_m:
                    mode_idx = (mode_idx + 1) % len(modes)
                    state, last_move, stats_text = initial_state(), None, ""
                elif event.key == pygame.K_l:
                    level_idx = (level_idx + 1) % len(levels)
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                pos = event.pos
                if buttons["new"].collidepoint(pos):
                    state, last_move, stats_text = initial_state(), None, ""
                elif buttons["mode"].collidepoint(pos):
                    mode_idx = (mode_idx + 1) % len(modes)
                    state, last_move, stats_text = initial_state(), None, ""
                elif buttons["level"].collidepoint(pos):
                    level_idx = (level_idx + 1) % len(levels)
                elif game_result(state) is None and not _is_ai_turn(state, modes[mode_idx]):
                    cell = _cell_at(pos)
                    if cell is not None and cell in legal_moves(state):
                        state = apply_move(state, cell)
                        last_move = cell

        if not running:
            break

        # ---- AI move --------------------------------------------------
        if game_result(state) is None and _is_ai_turn(state, modes[mode_idx]):
            _draw_game(screen, fonts, state, last_move,
                       f"AI ({'X' if state[5] == X else 'O'}) is thinking ...",
                       {b for b, _ in legal_moves(state)},
                       modes[mode_idx], levels[level_idx][0], buttons, mouse_pos)
            pygame.display.flip()

            ai.max_depth = levels[level_idx][1]
            ai.time_limit = levels[level_idx][2]
            move = ai.choose_move(state)
            if move is not None:
                state = apply_move(state, move)
                last_move = move
                stats_text = f"AI searched {ai.nodes:,} nodes"

            if modes[mode_idx] == "AI vs AI":
                pygame.time.delay(250)

        # ---- draw -----------------------------------------------------
        result = game_result(state)
        message = _status_text(state, modes[mode_idx], result)
        allowed = {b for b, _ in legal_moves(state)} if result is None else set()
        _draw_game(screen, fonts, state, last_move, message, allowed,
                   modes[mode_idx], levels[level_idx][0], buttons, mouse_pos,
                   stats_text)
        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _self_test():
    """Quick sanity checks that do not need pygame."""
    state = initial_state()
    assert len(legal_moves(state)) == 81

    # the next-board rule
    state = apply_move(state, (0, 4))
    assert state[4] == 4

    # winning a small board claims it on the macro board
    xb = [0] * 9
    xb[0] = 0b000000011                       # X owns cells 0 and 1 of board 0
    state = (tuple(xb), (0,) * 9, 0, 0, 0, X)
    assert apply_move(state, (0, 2))[2] & 1

    # three claimed boards in a row win the game
    state = (tuple(xb), (0,) * 9, 0b000000011, 0, 0, X)
    assert game_result(apply_move(state, (0, 2))) == X

    # the AI takes an immediate win
    ai = MinimaxAI(max_depth=4, time_limit=1.0)
    assert ai.choose_move(state) == (0, 2)

    print("Self-test passed.")


def main():
    parser = argparse.ArgumentParser(
        description="Ultimate Tic-Tac-Toe — minimax + alpha-beta")
    parser.add_argument("--self-test", action="store_true",
                        help="run the built-in sanity checks and exit")
    args = parser.parse_args()

    if args.self_test:
        _self_test()
    else:
        run_gui()


if __name__ == "__main__":
    main()
