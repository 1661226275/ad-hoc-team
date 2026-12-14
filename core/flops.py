"""Global FLOP counter for the numpy networks used inside planners (design doc 3, sections 6.3, 8).

Counts 2 x multiply-adds of the matrix products of every NumpyMLP forward pass that is actually
executed (a cached result never calls the network, so cache hits are not counted). Off by default;
`enable()` / `disable()` / `read()` / `reset()`."""

ENABLED = False
TOTAL = 0


def enable():
    global ENABLED
    ENABLED = True


def disable():
    global ENABLED
    ENABLED = False


def reset():
    global TOTAL
    TOTAL = 0


def read():
    return TOTAL


def add(n):
    global TOTAL
    TOTAL += int(n)
