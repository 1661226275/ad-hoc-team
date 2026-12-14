"""Privileged planner of the learning phase (design doc 2, section 3.2): UCT on the full state.

A real search tree is grown (unlike the official TEAMSTER planner, which only keeps statistics at
the root): nodes are states, actions are chosen by UCB at every level, a simulation stops when
it reaches a state that is not yet in the tree, that new leaf is added and evaluated with
V_G(x; k_bar) (or with a random rollout during warm-up / in the ablation), and the value is
backed up along the path. Teammates are simulated by the per-position models, transitions and
termination by the learned environment model; rewards inside the search are 1 on (predicted)
capture and 0 otherwise, as in TEAMSTER's planner.
"""
import numpy as np

NUM_ACTIONS = 4


class UCTPlanner:

    def __init__(self, iterations=300, cp=1.41, gamma=0.95, max_depth=5, rollout_depth=5, num_actions=NUM_ACTIONS):
        self.iterations, self.cp, self.gamma = iterations, cp, gamma
        self.max_depth, self.rollout_depth = max_depth, rollout_depth
        self.num_actions = num_actions

    def search(self, root_key, env, team, rng, leaf_value=None):
        """env: FrozenEnvModel, team: TeamSim, leaf_value: callable(key) -> float or None (rollout).
        Returns (action, Q_root, value_root)."""
        gamma, cp = self.gamma, self.cp
        NUM_ACTIONS = self.num_actions
        Qs, Ns = {}, {}
        leaf_cache = {}

        def step(key, a):
            return env.step(key, (a,) + team.sample(key, rng), rng)

        def rollout(key):
            ret, disc = 0.0, 1.0
            for _ in range(self.rollout_depth):
                key, r, term = step(key, int(rng.integers(NUM_ACTIONS)))
                ret += disc * r
                if term:
                    break
                disc *= gamma
            return ret

        def evaluate(key):
            if leaf_value is None:
                return rollout(key)
            v = leaf_cache.get(key)
            if v is None:
                v = min(1.0, max(0.0, leaf_value(key)))
                leaf_cache[key] = v
            return v

        def simulate(key, depth):
            Q = Qs.get(key)
            if Q is None:                                   # new leaf: add to the tree and evaluate
                Qs[key] = np.zeros(NUM_ACTIONS)
                Ns[key] = np.ones(NUM_ACTIONS)              # same initial counts as yaaf's MCTSNode
                return evaluate(key)
            N = Ns[key]
            ucb = Q + cp * np.sqrt(2.0 * np.log(N.sum()) / N)
            best = np.flatnonzero(ucb >= ucb.max() - 1e-12)
            a = int(best[rng.integers(len(best))]) if len(best) > 1 else int(best[0])
            nxt, r, term = step(key, a)
            if term:
                q = r
            elif depth + 1 >= self.max_depth:
                q = r + gamma * evaluate(nxt)
            else:
                q = r + gamma * simulate(nxt, depth + 1)
            N[a] += 1
            Q[a] += (q - Q[a]) / N[a]
            return q

        Qs[root_key] = np.zeros(NUM_ACTIONS)
        Ns[root_key] = np.ones(NUM_ACTIONS)
        for _ in range(self.iterations):
            simulate(root_key, 0)
        Q = Qs[root_key]
        best = np.flatnonzero(Q >= Q.max() - 1e-12)
        a = int(best[rng.integers(len(best))]) if len(best) > 1 else int(best[0])
        return a, Q, float(Q.max())
