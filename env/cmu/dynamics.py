"""Transition of the CMU navigation domains, ported from TEAMSTER cmu-domain/backend/environments/cmu.py.

Kept exactly: an agent on a goal cell never moves again; a move into a blocked cell (or off the grid) is cancelled;
agents move one after the other in index order and a move into a cell currently occupied by another agent (already
moved agents at their new cell) is cancelled; solved = every agent on a goal and no two agents on one cell.
Deviation (documented in design doc 3): the original rewards (+100) and terminates one step AFTER the solved state
(its reward is computed on the state before the transition); here the episode ends on reaching it.
Actions: UP, DOWN, LEFT, RIGHT, STAY (y grows downwards).
"""
from env.cmu.layouts import BLOCKED, GOAL

UP, DOWN, LEFT, RIGHT, STAY = range(5)
NUM_ACTIONS = 5
ACTION_MEANINGS = ("up", "down", "left", "right", "stay")
DELTA = {UP: (0, -1), DOWN: (0, 1), LEFT: (-1, 0), RIGHT: (1, 0), STAY: (0, 0)}


def next_cell(x, y, action, layout):
    if layout[y, x] == GOAL:
        return x, y
    rows, cols = layout.shape
    dx, dy = DELTA[int(action)]
    nx, ny = min(max(x + dx, 0), cols - 1), min(max(y + dy, 0), rows - 1)
    if layout[ny, nx] == BLOCKED:
        return x, y
    return nx, ny


def transition(positions, joint, layout, goals):
    """positions: list of (x, y) per agent -> next positions (list). A solved state is absorbing."""
    if solved(positions, goals):
        return list(positions)
    pos = list(positions)
    for i in range(len(pos)):
        nxt = next_cell(pos[i][0], pos[i][1], joint[i], layout)
        if any(j != i and pos[j] == nxt for j in range(len(pos))):
            nxt = pos[i]
        pos[i] = nxt
    return pos


def solved(positions, goals):
    if len(set(positions)) < len(positions):
        return False
    return all(p in goals for p in positions)
