"""TEAMSTER (Ribeiro et al., 2023), ported from the official pursuit-domain code:
agents/AdHocAgent.py, agents/plastic/PLASTICAgent.py, agents/plastic/model/*, models/TeamModel.py,
and yaaf's search/MCTSNode.py.

Kept exactly as in the official code:
  * training always plans with the team model being learned (`most_likely_model` returns the
    learning prior while trainable); evaluation plans with the arg-max belief model;
  * epsilon-greedy exploration annealed 0.5 -> 0.005 over 5000 *global* training steps;
  * the planner is yaaf's MCTSNode: UCB over the 4 root actions, each iteration = one simulated
    step + a random rollout (no tree is grown); rewards normalised to {0, 1} inside the search;
  * team model: one 48-48 network per teammate index, one gradient step per real step on a
    batch of 32 from a 15,000-transition memory that is reset for every new team;
  * environment model: most-likely direction per entity + learned terminal classifier;
  * polynomial-weights belief update with eta = 0.25, values rounded to 5 decimals; in
    evaluation beliefs are reset to uniform before each team (official `checkpoint_eval`);
  * at the end of a session the learned team model is stored in the library (inserted at the
    front) and a fresh one is created, whether or not the team was seen before.
Masked execution (L condition, `teamster.eval_conditions: [L]`): training is unchanged; at
evaluation the actor only gets the local observation and rebuilds a full state for the planner
by last-observation filling (TeamsterMaskedActor below).

Changed: inference runs on numpy copies of the networks (same numbers, faster), teams of any
composition are supported, and the environment-model cache is invalidated after updates
(see algos/common/env_model.py).

Auxiliary baselines of the TEAMSTER paper (restructure of 2026-11-30, experiments 3 and 4; Pursuit, G condition),
switched by `env_source` / `team_source` (learned | true; algos/common/true_model.py):
  * learns_team   (true env, learned team models): TEAMSTER with the real dynamics;
  * learns_env    (learned env, true team models): the real policies of every team met so far are in the library
                  from the start of its session (training plans with the current team's); the environment model
                  is learned as in TEAMSTER. The official LearnsEnvironmentAgent evaluates with priors[:-1], which
                  its library construction leaves empty; the paper's definition is implemented instead;
  * plastic_model (true env, true team models): nothing is learned; the library holds the real policies of the
                  teams met so far (added at the start of their session, as the official load_handcoded_prior);
                  training-time actions are random (the data are not used), so its curve is flat by construction.
The real team models are per teammate index in the session's training order (`debug_truth`, privileged by the
definition of these baselines), like the learned team models of TEAMSTER.
"""
import numpy as np

from algos.common.domain import make_domain
from algos.common.fastsim import FastSim
from algos.common.policy_model import PolicyModel, TeamSim
from core.agent_api import Agent, EvalActor, linear_annealing
from env.pursuit.utils import agent_directions

NUM_ACTIONS = 4


def flat_uct(root_key, sim_step, iterations, max_depth, cp, gamma, rng, num_actions=NUM_ACTIONS):
    """yaaf.search.MCTSNode.uct_search for a root node (port).

    sim_step(key, action) -> (next_key, reward01, terminal).
    First call to `simulate`: the root is new, so every action is expanded once; then, as in every
    later iteration, the UCB-maximising action is expanded. `expand` = one simulated step followed
    by a uniformly random rollout of depth max_depth - 1."""
    NUM_ACTIONS = num_actions
    Q = np.zeros(NUM_ACTIONS)
    N = np.ones(NUM_ACTIONS)

    def rollout(key, depth):
        ret, disc = 0.0, 1.0
        while depth > 0:
            key, r, term = sim_step(key, int(rng.integers(NUM_ACTIONS)))
            ret += disc * r
            if term:
                break
            disc *= gamma
            depth -= 1
        return ret

    def expand(a):
        nxt, r, term = sim_step(root_key, a)
        q = r if term else r + gamma * rollout(nxt, max_depth - 1)
        N[a] += 1
        Q[a] += (q - Q[a]) / N[a]

    for a in range(NUM_ACTIONS):
        expand(a)
    for _ in range(iterations):
        ucb = Q + cp * np.sqrt(2 * np.log(N.sum()) / N)
        expand(int(ucb.argmax()))
    return int(Q.argmax()), Q


class TeamModel:
    """models/TeamModel.py: one policy network per teammate index + replay memory."""

    def __init__(self, num_teammates, fs, layers, lr, batch_size, memory_size, rng):
        self.num_teammates = num_teammates
        self.fs = fs
        self.models = [PolicyModel(layers, lr, fs.phi_dim, fs.num_actions) for _ in range(num_teammates)]
        self.batch_size = batch_size
        self.memory_size = memory_size
        self.rng = rng
        self._X = np.zeros((memory_size, num_teammates, fs.phi_dim), dtype=np.float32)
        self._y = np.zeros((memory_size, num_teammates), dtype=np.int64)
        self._size = 0
        self._ptr = 0

    def replay_fit(self, key, mates):
        for n in range(self.num_teammates):
            self._X[self._ptr, n] = self.fs.teammate_features(key, n + 1)
            self._y[self._ptr, n] = mates[n]
        self._ptr = (self._ptr + 1) % self.memory_size
        self._size = min(self._size + 1, self.memory_size)
        idx = self.rng.choice(self._size, size=min(self._size, self.batch_size), replace=False)
        for n, model in enumerate(self.models):
            model.fit_batch(self._X[idx, n], self._y[idx, n])

    def frozen_nets(self):
        return [m.frozen() for m in self.models]


class TeamsterEvalActor(EvalActor):
    condition = "G"

    def __init__(self, priors, env, cfg, world_size, spec=None):
        self.priors = priors                # list of lists of NumpyMLP (library first, learning prior last)
        self.env = env                      # FrozenEnvModel (sample=False)
        self.cfg = cfg
        self.world_size = world_size
        self.spec = spec                    # domain of the simulator (None: Pursuit)
        self._sims = None

    def reset_team(self, seed):
        self.rng = np.random.default_rng(seed)
        fs = make_domain(self.spec).fast_sim() if self.spec is not None else FastSim(self.world_size)
        # a prior is a list of frozen networks, or a ready simulator (true team model, algos/common/true_model.py)
        self._sims = [nets if hasattr(nets, "likelihood") else TeamSim(nets, fs) for nets in self.priors]
        self.beliefs = np.zeros(len(self.priors)) + 1 / len(self.priors)

    def act(self, key, obs):
        sim = self._sims[int(self.beliefs.argmax())]
        env, rng = self.env, self.rng
        step = lambda k, a: env.step(k, (a,) + sim.sample(k, rng), rng)
        a, _ = flat_uct(key, step, self.cfg["iterations"], self.cfg["max_depth"], self.cfg["cp"],
                        self.cfg["gamma"], rng, self.cfg.get("num_actions", NUM_ACTIONS))
        return a

    def observe(self, key, action, mates, next_key):
        if len(self.priors) == 1:
            return
        for i, sim in enumerate(self._sims):
            loss = 1 - sim.likelihood(key, mates)
            self.beliefs[i] *= 1 - self.cfg["eta"] * loss
            self.beliefs[i] = float("{0:.5f}".format(self.beliefs[i]))
        total = self.beliefs.sum()
        self.beliefs = self.beliefs / total if total > 0 else np.zeros(len(self.priors)) + 1 / len(self.priors)


def _wrapped(d, size):
    d %= size
    return d - size if d > size // 2 else d


class TeamsterMaskedActor(TeamsterEvalActor):
    """TEAMSTER executed on the local observation only (key is None).

    The planner needs a concrete full state, rebuilt every step by last-observation filling:
      * own position and visible entities: as observed;
      * an unseen entity stays at its last observed (or guessed) position, unless that cell is now
        inside the view (it is not there any more) or taken; then it, like an entity never seen in
        this episode, is put on a uniformly random free cell outside the view, and that guess is
        kept until contradicted.
    Beliefs: the TEAMSTER polynomial-weights update, using only the teammates visible at both t and
    t+1 whose displacement is exactly one cell (their action); the likelihood is evaluated on the
    rebuilt state at t. No visible teammate -> no update.
    Every episode starts from uniform beliefs and an empty memory (episode_independent), as the
    other L-condition methods, which also identify the team within one episode."""
    condition = "L"
    episode_independent = True

    def __init__(self, priors, env, cfg, world_size, view_radius, num_teammates):
        super().__init__(priors, env, cfg, world_size)
        self.r = view_radius
        self.N = num_teammates
        self._dir_to_action = {d: i for i, d in enumerate(agent_directions())}

    def reset_episode(self):
        self.last = [None] * (self.N + 1)            # teammates 1..N, then the prey
        self.prev_visible = None
        self.prev_key = None

    def _in_view(self, own, p):
        w, h = self.world_size
        return abs(_wrapped(p[0] - own[0], w)) <= self.r and abs(_wrapped(p[1] - own[1], h)) <= self.r

    def _rebuild(self, obs):
        w, h = self.world_size
        own = (int(round(obs[0] * (w - 1))), int(round(obs[1] * (h - 1))))
        visible = {}
        for e in range(self.N + 1):
            base = 2 + 3 * e
            if obs[base] > 0.5:
                visible[e] = ((own[0] + int(round(obs[base + 1] * self.r))) % w,
                              (own[1] + int(round(obs[base + 2] * self.r))) % h)
        taken = {own} | set(visible.values())
        pos = dict(visible)
        for e in range(self.N + 1):                  # unseen entities keeping their last position
            if e in pos:
                continue
            p = self.last[e]
            if p is not None and not self._in_view(own, p) and p not in taken:
                pos[e] = p
                taken.add(p)
        free = [(x, y) for x in range(w) for y in range(h)
                if (x, y) not in taken and not self._in_view(own, (x, y))]
        for e in range(self.N + 1):                  # never seen / contradicted: random guess
            if e in pos:
                continue
            p = free.pop(int(self.rng.integers(len(free))))
            pos[e] = p
        self.last = [pos[e] for e in range(self.N + 1)]
        key = own + tuple(c for e in range(self.N + 1) for c in pos[e])
        return tuple(int(v) for v in key), visible

    def _update_beliefs(self, visible):
        if self.prev_visible is None or len(self.priors) == 1:
            return
        w, h = self.world_size
        mates = {}
        for n in range(self.N):
            if n in visible and n in self.prev_visible:
                (x0, y0), (x1, y1) = self.prev_visible[n], visible[n]
                d = (_wrapped(x1 - x0, w), _wrapped(y1 - y0, h))
                if d in self._dir_to_action:
                    mates[n] = self._dir_to_action[d]
        if not mates:
            return
        for i, sim in enumerate(self._sims):
            pol = sim.policies(self.prev_key)
            lik = 1.0
            for n, a in mates.items():
                lik *= pol[n][a]
            self.beliefs[i] *= 1 - self.cfg["eta"] * (1 - float(lik))
            self.beliefs[i] = float("{0:.5f}".format(self.beliefs[i]))
        total = self.beliefs.sum()
        self.beliefs = self.beliefs / total if total > 0 else np.zeros(len(self.priors)) + 1 / len(self.priors)

    def act(self, key, obs):
        rebuilt, visible = self._rebuild(obs)
        self._update_beliefs(visible)
        self.prev_visible, self.prev_key = visible, rebuilt
        return super().act(rebuilt, obs)

    def observe(self, key, action, mates, next_key):
        raise RuntimeError("the masked TEAMSTER actor must not receive privileged information")


class LbfTeamsterMaskedActor(TeamsterEvalActor):
    """TEAMSTER executed on the local LBF observation only (LBF plan of 2026-11-28, section 3.5).

    Full state rebuilt every step by last-observation filling, adapted to the bounded grid and static food:
      * own position / level and visible teammates and food: as observed;
      * a teammate out of view stays at its last observed cell unless that cell is now in view or taken; then, like
        a teammate never seen, it goes to a uniformly random free cell outside the view (kept until contradicted);
        the level of a never-seen teammate is the minimum player level;
      * food does not move: once seen it is remembered; a remembered food whose cell is in view but which is not
        visible has been loaded (level 0); a never-seen food is put on a random free inner cell outside the view
        (kept until its cell comes into view) with the typical level of the food rule;
      * food_total = sum of the remembered / guessed initial levels.
    Beliefs: as the Pursuit masked actor, from teammates visible at t and t+1 that moved exactly one cell
    (standing still is ambiguous: NONE, LOAD or a failed move)."""
    condition = "L"
    episode_independent = True
    _MOVE = {(-1, 0): 1, (1, 0): 2, (0, -1): 3, (0, 1): 4}

    def __init__(self, priors, env, cfg, spec):
        super().__init__(priors, env, cfg, spec.world_size, spec)
        dom = make_domain(spec)
        self.rows, self.cols = spec.world_size
        self.r, self.N, self.F = spec.view_radius, spec.num_teammates, dom.num_food
        self.ls, self.fsc = dom.level_scale, dom.food_scale
        p = spec.params
        self.lmin = int(p["min_player_level"])
        self.food_guess = max(1, int(round(self.fsc / 2)))

    def reset_episode(self):
        self.mate_last = [None] * self.N                       # (cell, level)
        self.food_mem = [None] * self.F                        # [cell, initial level, loaded]
        self.food_guess_cell = [None] * self.F
        self.prev_visible = None
        self.prev_key = None

    def _in_view(self, own, p):
        return abs(p[0] - own[0]) <= self.r and abs(p[1] - own[1]) <= self.r

    def _free_cell(self, own, taken, inner=False):
        lo = 1 if inner else 0
        cells = [(i, j) for i in range(lo, self.rows - lo) for j in range(lo, self.cols - lo)
                 if (i, j) not in taken and not self._in_view(own, (i, j))]
        if not cells:
            cells = [(i, j) for i in range(lo, self.rows - lo) for j in range(lo, self.cols - lo) if (i, j) not in taken]
        return cells[int(self.rng.integers(len(cells)))]

    def _rebuild(self, obs):
        own = (int(round(obs[0] * (self.rows - 1))), int(round(obs[1] * (self.cols - 1))))
        own_lvl = int(round(obs[2] * self.ls))
        visible = {}
        for n in range(self.N):
            b = 3 + 4 * n
            if obs[b] > 0.5:
                visible[n] = ((own[0] + int(round(obs[b + 1] * self.r)), own[1] + int(round(obs[b + 2] * self.r))),
                              int(round(obs[b + 3] * self.ls)))
        for j in range(self.F):
            b = 3 + 4 * self.N + 4 * j
            if obs[b] > 0.5:
                cell = (own[0] + int(round(obs[b + 1] * self.r)), own[1] + int(round(obs[b + 2] * self.r)))
                self.food_mem[j] = [cell, int(round(obs[b + 3] * self.fsc)), False]
                self.food_guess_cell[j] = None
            elif self.food_mem[j] is not None and not self.food_mem[j][2] and self._in_view(own, self.food_mem[j][0]):
                self.food_mem[j][2] = True                   # its cell is in view and it is gone: loaded
        taken = {own} | {c for c, _ in visible.values()}
        food_cells = {self.food_mem[j][0] for j in range(self.F) if self.food_mem[j] is not None}
        taken |= food_cells
        foods = []
        for j in range(self.F):
            m = self.food_mem[j]
            if m is not None:
                foods.append((m[0], 0 if m[2] else m[1], m[1]))
                continue
            g = self.food_guess_cell[j]
            if g is None or self._in_view(own, g) or g in taken:
                g = self.food_guess_cell[j] = self._free_cell(own, taken, inner=True)
            taken.add(g)
            foods.append((g, self.food_guess, self.food_guess))
        mates = []
        for n in range(self.N):
            if n in visible:
                cell, lvl = visible[n]
            else:
                last = self.mate_last[n]
                lvl = last[1] if last is not None else self.lmin
                if last is not None and not self._in_view(own, last[0]) and last[0] not in taken:
                    cell = last[0]
                else:
                    cell = self._free_cell(own, taken)
            taken.add(cell)
            mates.append((cell, lvl))
            self.mate_last[n] = (cell, lvl)
        key = [own[0], own[1], own_lvl]
        for cell, lvl in mates:
            key += [cell[0], cell[1], lvl]
        for cell, lvl, _ in foods:
            key += [cell[0], cell[1], lvl]
        key.append(sum(init for _, _, init in foods))
        return tuple(int(v) for v in key), {n: c for n, (c, _) in visible.items()}

    def _update_beliefs(self, visible):
        if self.prev_visible is None or len(self.priors) == 1:
            return
        mates = {}
        for n in range(self.N):
            if n in visible and n in self.prev_visible:
                d = (visible[n][0] - self.prev_visible[n][0], visible[n][1] - self.prev_visible[n][1])
                if d in self._MOVE:
                    mates[n] = self._MOVE[d]
        if not mates:
            return
        for i, sim in enumerate(self._sims):
            pol = sim.policies(self.prev_key)
            lik = 1.0
            for n, a in mates.items():
                lik *= pol[n][a]
            self.beliefs[i] *= 1 - self.cfg["eta"] * (1 - float(lik))
            self.beliefs[i] = float("{0:.5f}".format(self.beliefs[i]))
        total = self.beliefs.sum()
        self.beliefs = self.beliefs / total if total > 0 else np.zeros(len(self.priors)) + 1 / len(self.priors)

    def act(self, key, obs):
        rebuilt, visible = self._rebuild(obs)
        self._update_beliefs(visible)
        self.prev_visible, self.prev_key = visible, rebuilt
        return TeamsterEvalActor.act(self, rebuilt, obs)

    def observe(self, key, action, mates, next_key):
        raise RuntimeError("the masked TEAMSTER actor must not receive privileged information")


class CmuTeamsterMaskedActor(TeamsterEvalActor):
    """TEAMSTER executed on the local observation of the CMU navigation domains (2026-11-30).
    Last-observation filling on the bounded map with walls: own position and visible teammates as observed; an
    unseen teammate stays at its last observed cell unless that cell is now in view or taken, otherwise (or if never
    seen) it is put on a uniformly random open cell outside the view, kept until contradicted. Beliefs as the Pursuit
    masked actor: teammates visible at t and t+1 that moved exactly one cell (standing still is ambiguous)."""
    condition = "L"
    episode_independent = True
    _MOVE = {(0, -1): 0, (0, 1): 1, (-1, 0): 2, (1, 0): 3}

    def __init__(self, priors, env, cfg, spec):
        super().__init__(priors, env, cfg, spec.world_size, spec)
        from env.cmu import layouts
        lay = layouts.load(spec.params["layout"])
        self.rows, self.cols = lay.shape
        self.open = [(x, y) for y in range(self.rows) for x in range(self.cols) if lay[y, x] != layouts.BLOCKED]
        self.r, self.N = spec.view_radius, spec.num_teammates

    def reset_episode(self):
        self.last = [None] * self.N
        self.prev_visible = None
        self.prev_key = None

    def _in_view(self, own, p):
        return abs(p[0] - own[0]) <= self.r and abs(p[1] - own[1]) <= self.r

    def _rebuild(self, obs):
        own = (int(round(obs[0] * (self.cols - 1))), int(round(obs[1] * (self.rows - 1))))
        visible = {}
        for n in range(self.N):
            b = 2 + 3 * n
            if obs[b] > 0.5:
                visible[n] = (own[0] + int(round(obs[b + 1] * self.r)), own[1] + int(round(obs[b + 2] * self.r)))
        taken = {own} | set(visible.values())
        pos = dict(visible)
        for n in range(self.N):
            if n in pos:
                continue
            p = self.last[n]
            if p is not None and not self._in_view(own, p) and p not in taken:
                pos[n] = p
                taken.add(p)
        for n in range(self.N):
            if n in pos:
                continue
            free = [c for c in self.open if c not in taken and not self._in_view(own, c)] or \
                   [c for c in self.open if c not in taken]
            pos[n] = free[int(self.rng.integers(len(free)))]
            taken.add(pos[n])
        self.last = [pos[n] for n in range(self.N)]
        key = own + tuple(v for n in range(self.N) for v in pos[n])
        return tuple(int(v) for v in key), visible

    def _update_beliefs(self, visible):
        if self.prev_visible is None or len(self.priors) == 1:
            return
        mates = {}
        for n in range(self.N):
            if n in visible and n in self.prev_visible:
                d = (visible[n][0] - self.prev_visible[n][0], visible[n][1] - self.prev_visible[n][1])
                if d in self._MOVE:
                    mates[n] = self._MOVE[d]
        if not mates:
            return
        for i, sim in enumerate(self._sims):
            pol = sim.policies(self.prev_key)
            lik = 1.0
            for n, a in mates.items():
                lik *= pol[n][a]
            self.beliefs[i] *= 1 - self.cfg["eta"] * (1 - float(lik))
            self.beliefs[i] = float("{0:.5f}".format(self.beliefs[i]))
        total = self.beliefs.sum()
        self.beliefs = self.beliefs / total if total > 0 else np.zeros(len(self.priors)) + 1 / len(self.priors)

    def act(self, key, obs):
        rebuilt, visible = self._rebuild(obs)
        self._update_beliefs(visible)
        self.prev_visible, self.prev_key = visible, rebuilt
        return TeamsterEvalActor.act(self, rebuilt, obs)

    def observe(self, key, action, mates, next_key):
        raise RuntimeError("the masked TEAMSTER actor must not receive privileged information")


class TeamsterAgent(Agent):
    name = "teamster"
    conditions = ("G",)

    def __init__(self, cfg, spec, seed):
        self.cfg = cfg
        self.spec = spec
        self.conditions = tuple(cfg.get("eval_conditions", ("G",)))
        self.rng = np.random.default_rng(seed)
        self.dom = make_domain(spec)                        # domain interface (algos/common/domain.py)
        self.A = self.dom.num_actions
        self.fs = self.dom.fast_sim()
        self.env_true = cfg.get("env_source", "learned") == "true"
        self.team_true = cfg.get("team_source", "learned") == "true"
        if (self.env_true or self.team_true) and spec.env != "pursuit":
            raise NotImplementedError("the true-model baselines are implemented for Pursuit only")
        self.name = {(False, False): "teamster", (True, False): "learns_team", (False, True): "learns_env",
                     (True, True): "plastic_model"}[(self.env_true, self.team_true)]
        if self.env_true:
            from algos.common.true_model import TruePursuitEnv
            self.env_model = TruePursuitEnv(spec.world_size)
        else:
            self.env_model = self.dom.env_model(cfg, sample=False, seed=seed + 1,
                                                stale_cache=cfg.get("official_stale_env_cache", False))
        self._true_current = None
        self.library = []                   # frozen team models, newest first (official `load_learnt_prior`)
        self.learning = self._new_team_model()
        self.total_training_timesteps = 0
        self._sim = None
        self.search_cfg = {"iterations": cfg["mcts_iterations"], "max_depth": spec.world_size[0],
                           "cp": cfg["mcts_cp"], "gamma": cfg["mcts_gamma"], "eta": cfg["eta"], "num_actions": self.A}

    def _new_team_model(self):
        return TeamModel(self.spec.num_teammates, self.fs, self.cfg["team_layers"], self.cfg["lr"],
                         self.cfg["batch_size"], self.cfg["memory_size"], self.rng)

    def exploration_rate(self):
        return linear_annealing(self.total_training_timesteps, self.cfg["final_exploration_timestep"],
                                self.cfg["start_exploration_rate"], self.cfg["end_exploration_rate"])

    def begin_session(self, session_idx):
        if self.team_true:                                  # the current team's real policies join the library
            from algos.common.true_model import TrueTeamSim
            from env.registry import pursuit_teammate_view
            self._true_current = TrueTeamSim(tuple(self.debug_truth), self.spec.world_size, self.A,
                                             *pursuit_teammate_view(self.spec))
            self.library.insert(0, self._true_current)
            self._sim = None

    def act_train(self, key, obs, episode_start):
        if self.env_true and self.team_true:                # PLASTIC-Model learns nothing: the data are not used
            return int(self.rng.integers(self.A))
        if self.rng.uniform(0, 1) < self.exploration_rate():
            return int(self.rng.integers(self.A))
        if self._sim is None:
            self._sim = self._true_current if self.team_true else TeamSim(self.learning.frozen_nets(), self.fs)
        sim, env, rng = self._sim, self.env_model.frozen(), self.rng
        step = lambda k, a: env.step(k, (a,) + sim.sample(k, rng), rng)
        c = self.search_cfg
        a, _ = flat_uct(key, step, c["iterations"], c["max_depth"], c["cp"], c["gamma"], rng, self.A)
        return a

    def observe_train(self, tr, progress):
        self.total_training_timesteps += 1
        if not self.team_true:
            self.learning.replay_fit(tr.key, tr.mates)
            self._sim = None                                # official: prediction cache cleared on fit
        if not self.env_true:
            joint = (tr.action,) + tuple(tr.mates)
            self.env_model.replay_fit(tr.key, joint, tr.next_key, tr.terminated)

    def end_session(self):
        if self.team_true:                                  # the real model is already in the library
            self._sim = None
            return
        # official `learn_team`: store the learned model, start a fresh one
        self.library.insert(0, self.learning.frozen_nets())
        self.learning = self._new_team_model()
        self._sim = None

    def make_eval_actor(self, condition, eval_session):
        if self.team_true:
            if condition != "G":
                raise ValueError("the true-team baselines are evaluated in the G condition only")
            return TeamsterEvalActor(list(self.library), self.env_model.snapshot(), self.search_cfg,
                                     self.spec.world_size, None)
        priors = list(self.library) + [self.learning.frozen_nets()]
        env = self.env_model.snapshot()                     # independent copy with its own cache
        if condition == "L":
            if self.spec.env == "lbf":
                return LbfTeamsterMaskedActor(priors, env, self.search_cfg, self.spec)
            if self.spec.env in ("ntu", "isr", "pentagon"):
                return CmuTeamsterMaskedActor(priors, env, self.search_cfg, self.spec)
            return TeamsterMaskedActor(priors, env, self.search_cfg, self.spec.world_size,
                                       self.spec.view_radius, self.spec.num_teammates)
        return TeamsterEvalActor(priors, env, self.search_cfg, self.spec.world_size,
                                 self.spec if self.spec.env != "pursuit" else None)

    def diagnostics(self):
        return {"library_size": len(self.library), "exploration_rate": self.exploration_rate(),
                "env_move_acc": round(self.env_model.movement_accuracy(), 3)}
