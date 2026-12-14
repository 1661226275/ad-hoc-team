"""CMU grid-world layouts of TEAMSTER (third_party/teamster/cmu-domain/backend/environments/cmu_gridworld_py/layouts.py,
copied; Ribeiro et al., 2023, section 5.1). Cells: X blocked, O open, S start, G goal (exit). Positions are (x, y) =
(column, row), as in the original."""
import numpy as np

X, O, S, G = range(4)
BLOCKED, OPEN, START, GOAL = range(4)

ntu = np.array([
    [X, X, X, X, X, X, X, X],
    [X, X, X, X, G, X, X, X],
    [X, X, S, O, O, S, X, X],
    [X, G, O, X, X, O, X, X],
    [X, X, O, X, X, O, G, X],
    [X, X, S, O, O, S, X, X],
    [X, X, X, G, X, X, X, X],
    [X, X, X, X, X, X, X, X]
])

isr = np.array([
    [X, X, X, X, X, X, X, X, X, X, X],
    [X, X, S, X, O, X, O, X, G, X, X],
    [X, G, O, O, O, O, O, O, O, O, X],
    [X, X, O, X, X, X, X, X, O, X, X],
    [X, O, O, X, X, X, X, X, O, S, X],
    [X, X, O, X, X, X, X, X, O, X, X],
    [X, S, O, X, X, X, X, X, O, O, X],
    [X, X, O, X, O, X, X, X, O, X, X],
    [X, O, O, O, O, O, O, O, O, O, X],
    [X, X, X, O, O, X, O, X, O, X, X],
    [X, X, X, G, O, X, X, X, X, X, X],
    [X, X, X, X, X, X, X, X, X, X, X]
])

pentagon = np.array([
    [X, X, X, X, X, X, X, X, X, X, X, X, X],
    [X, X, G, O, O, O, O, O, O, O, O, X, X],
    [X, X, O, X, X, X, O, X, X, X, O, X, X],
    [X, X, O, X, X, X, O, X, X, X, O, X, X],
    [X, X, O, X, X, O, S, O, G, X, O, X, X],
    [X, X, O, O, O, O, X, O, O, O, O, O, X],
    [X, X, O, X, X, S, O, S, X, X, O, X, X],
    [X, X, O, X, X, X, O, X, X, X, O, X, X],
    [X, X, O, X, X, X, O, G, X, X, O, X, X],
    [X, O, O, O, O, O, O, O, O, O, O, X, X],
    [X, X, X, X, X, X, X, X, X, X, X, X, X]
])

LAYOUTS = {"ntu": ntu, "isr": isr, "pentagon": pentagon}


def load(name):
    return LAYOUTS[name]


def _cells(layout, tags):
    """Cells with the given tags in the original's order: x (column) outer, y (row) inner."""
    rows, cols = layout.shape
    return [(x, y) for x in range(cols) for y in range(rows) if layout[y, x] in tags]


def goals(layout):
    return _cells(layout, (GOAL,))


def obstacles(layout):
    return _cells(layout, (BLOCKED,))


def start_positions(layout):
    return _cells(layout, (START,))
