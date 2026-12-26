"""Interface every method implements so that one runner drives all of them.

Information available (design doc 3, section 3):
  training   : full state, all teammates' actions, session boundaries, teammate indices within
               the session. Never the team composition / identity.
  execution G: full state + teammates' actions.
  execution L: local observation + own actions only (the runner passes key=None and never
               calls `observe`).
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class EnvSpec:
    world_size: tuple = (5, 5)
    view_radius: int = 1
    num_teammates: int = 3
    num_actions: int = 4
    obs_dim: int = 14
    max_steps: int = 150
    gamma: float = 0.95
    env: str = "pursuit"
    state_dim: int = 10                         # length of env.registry.state_vector
    params: dict = field(default_factory=dict)  # environment-specific settings (see env/registry.py)


@dataclass
class Transition:
    key: tuple              # full state before the step (flat tuple)
    obs: np.ndarray         # local observation before the step
    action: int             # ad hoc agent's action
    mates: tuple            # teammates' actions, index n-1 <-> teammate n
    reward: float           # environment reward (+100 capture / -1)
    next_key: tuple
    next_obs: np.ndarray
    terminated: bool        # prey captured
    truncated: bool         # episode cut by the step cap or by the end of training
    episode_start: bool     # this was the first step of an episode
    team_id: int = -1       # index of the training team (0..K_r-1) when known during training


class Agent:
    name = "agent"
    conditions = ("L",)

    def begin_training(self, train_labels, train_orders):
        """Called once before the ODITS-style continuous training loop.
        `train_labels`: list of training team strings; `train_orders`: list/dict of teammate orders.
        Default delegates to `begin_interleaved` if overridden by an interleaved wrapper, else `begin_session(0)`."""
        if type(self).begin_interleaved is not Agent.begin_interleaved:
            orders = ({l: o for l, o in zip(train_labels, train_orders)}
                      if not isinstance(train_orders, dict) else train_orders)
            self.begin_interleaved(train_labels, orders)
        else:
            self.begin_session(0)

    def set_team(self, team_idx, label):
        """Called at the start of every training episode when a training team is sampled."""
        self.set_label(label)

    def episode_teammates(self):
        """Optional: return a sequence of N instantiated teammate objects for the next training
        episode, or None to sample a real training team as usual."""
        return None

    def begin_session(self, session_idx):
        pass

    def act_train(self, key, obs, episode_start):
        raise NotImplementedError

    def observe_train(self, tr, progress):
        """Called after every real step. progress in (0, 1]: fraction of total training steps done."""
        raise NotImplementedError

    def end_session(self):
        pass

    def before_checkpoint(self, global_step):
        """Called before evaluation at `global_step` (`0` on the initial checkpoint before training)."""
        pass

    def before_dense_checkpoint(self, pct):
        """Before an evaluation-only checkpoint (config `dense_checkpoints`). Must leave everything
        that training uses unchanged (parameters, buffers, random streams), so that a run with dense
        checkpoints trains exactly like one without them. Default: nothing."""
        pass

    def make_eval_actor(self, condition, eval_session=None):
        """Frozen, picklable actor. `eval_session` is None in ODITS-style continuous training."""
        raise NotImplementedError

    def eval_candidates(self, condition, eval_session=None):
        """Optional: {label: actor}. When a method returns several candidates for a team, the runner
        evaluates all of them and reports the best in hindsight. None = use `make_eval_actor`."""
        return None

    def diagnostics(self):
        return {}

    # ------------------------------------------------------------------ interleaved training (protocol M control)
    # ODITS-style interleaved training (design doc 3, protocol M; user 2026-12-08): every episode's team is one of the
    # training policies drawn at random, and the method is told which one (the label) at the episode start; the
    # labels only group the data the way session boundaries do. The run is cut into blocks of T real steps (as many
    # as the training policies); `end_block` is the analogue of `end_session` (library integration).
    # Defaults: a label-free method trains as in one long session (ODITS).
    def begin_interleaved(self, labels, orders):
        """`labels`: the training letters; `orders`: {label: teammate order} (diagnostics only, like debug_truth)."""
        self.begin_session(0)

    def set_label(self, label):
        """Called before the first step of every training episode."""
        pass

    def end_block(self, block_idx, last):
        """After every block of T real steps; `last` for the final block."""
        if last:
            self.end_session()

    # diagnostics only: never used for learning or acting
    debug_truth = None
    last_episode_kind = "train"


class EvalActor:
    condition = "L"

    def reset_team(self, seed):
        """Called once before the episodes of one evaluation team."""
        pass

    def reset_episode(self):
        pass

    def act(self, key, obs):
        raise NotImplementedError

    def observe(self, key, action, mates, next_key):
        """G condition only."""
        pass


class RandomActor(EvalActor):
    condition = "L"

    def __init__(self, num_actions=4):
        self.num_actions = num_actions

    def reset_team(self, seed):
        self.rng = np.random.default_rng(seed)

    def act(self, key, obs):
        return int(self.rng.integers(self.num_actions))


def linear_annealing(current_timestep, final_timestep, start_value, final_value):
    """yaaf.policies.linear_annealing (verbatim behaviour)."""
    percentage = min(1.0, current_timestep / final_timestep if final_timestep != 0 else 0)
    current_eps = (final_value - start_value) * percentage + final_value - (final_value - start_value)
    return round(current_eps, 4)
