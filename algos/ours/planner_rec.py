"""Privileged UCT planner with recurrent teammates (design doc 2, section 10.3; ours_z.recurrent).

As algos/ours/planner.py, but nodes are keyed by their path from the root, (action, teammates' actions, next state)
per level, not by the state key: with teammate memory the same x can be reached with different teammate states.
Every node carries
  * the team model's state (member models of z_hat^G, or the decoder at a latent for a variant episode), used to
    sample the teammates' actions at that node;
  * s^dec, the decoder state under the planner's condition, read by V_G at the leaves.
Random numbers are drawn in the order of planner.UCTPlanner (teammates, then the environment).
"""
import numpy as np


class _Node:
    __slots__ = ("key", "ts", "sd", "Q", "N", "children", "cum", "value")

    def __init__(self, key, ts, sd):
        self.key, self.ts, self.sd = key, ts, sd
        self.Q = self.N = self.cum = self.value = None
        self.children = {}


class RecUCTPlanner:

    def __init__(self, iterations=300, cp=1.41, gamma=0.95, max_depth=5, rollout_depth=5, num_actions=4,
                 value_clip=(0.0, 1.0)):
        self.iterations, self.cp, self.gamma = iterations, cp, gamma
        self.max_depth, self.rollout_depth = max_depth, rollout_depth
        self.num_actions = num_actions
        self.value_clip = value_clip

    def search(self, root_key, env, team, root_ts, rng, leaf_value=None, tracker=None, root_sd=None):
        """team: probs(key, ts) -> [N, A], advance(key, ts, mates) -> ts'; tracker: advance(key, sd, mates) (s^dec),
        leaf_value(key, sd) -> float or None (random rollouts). Returns (action, Q_root, value_root)."""
        gamma, cp, A = self.gamma, self.cp, self.num_actions

        def cum_of(node):
            if node.cum is None:
                node.cum = np.cumsum(team.probs(node.key, node.ts), -1)
            return node.cum

        def sample(cum):
            u = rng.random(len(cum))
            return tuple(min(int(np.searchsorted(c, x)), A - 1) for c, x in zip(cum, u))

        def rollout(key, ts):
            ret, disc = 0.0, 1.0
            for _ in range(self.rollout_depth):
                a = int(rng.integers(A))
                mates = sample(np.cumsum(team.probs(key, ts), -1))
                nk, r, term = env.step(key, (a,) + mates, rng)
                ts = team.advance(key, ts, mates)
                key = nk
                ret += disc * r
                if term:
                    break
                disc *= gamma
            return ret

        def evaluate(node):
            if leaf_value is None:
                return rollout(node.key, node.ts)
            if node.value is None:
                v = float(leaf_value(node.key, node.sd))
                if self.value_clip is not None:
                    v = min(self.value_clip[1], max(self.value_clip[0], v))
                node.value = v
            return node.value

        def child(node, a, mates, nk):
            ck = (a, mates, nk)
            c = node.children.get(ck)
            if c is None:
                sd = tracker.advance(node.key, node.sd, mates) if tracker is not None else None
                c = node.children[ck] = _Node(nk, team.advance(node.key, node.ts, mates), sd)
            return c

        def simulate(node, depth):
            if node.Q is None:                              # new leaf
                node.Q = np.zeros(A)
                node.N = np.ones(A)
                return evaluate(node)
            ucb = node.Q + cp * np.sqrt(2.0 * np.log(node.N.sum()) / node.N)
            best = np.flatnonzero(ucb >= ucb.max() - 1e-12)
            a = int(best[rng.integers(len(best))]) if len(best) > 1 else int(best[0])
            mates = sample(cum_of(node))
            nk, r, term = env.step(node.key, (a,) + mates, rng)
            if term:
                q = r
            else:
                c = child(node, a, mates, nk)
                q = r + gamma * (evaluate(c) if depth + 1 >= self.max_depth else simulate(c, depth + 1))
            node.N[a] += 1
            node.Q[a] += (q - node.Q[a]) / node.N[a]
            return q

        root = _Node(root_key, root_ts, root_sd)
        root.Q = np.zeros(A)
        root.N = np.ones(A)
        for _ in range(self.iterations):
            simulate(root, 0)
        Q = root.Q
        best = np.flatnonzero(Q >= Q.max() - 1e-12)
        a = int(best[rng.integers(len(best))]) if len(best) > 1 else int(best[0])
        return a, Q, float(Q.max())
