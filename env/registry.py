"""Environment registry: the framework (runner, evaluator, reference lines, model-free baselines)
talks to an environment only through this module.

An environment package provides
    AHT env class      reset() -> state (with .key), observe(state) -> local observation,
                       step(a) -> (next_state, reward, terminated, truncated, teammate_actions)
    seat policy        callable(key, rng) -> action: a hand-coded teammate type sitting in the
                       ad hoc agent's seat (the "original teammate" reference line)
    state vector       normalised flat float vector of the full state (training-time input of
                       methods that use the full state without a domain model, e.g. ODITS)
"""
import numpy as np

ENVS = ("pursuit", "lbf", "ntu", "isr", "pentagon")
CMU_ENVS = ("ntu", "isr", "pentagon")            # TEAMSTER's CMU navigation domains (env/cmu)
LBF_ENV_KEYS = ("num_food", "min_player_level", "max_player_level", "min_food_level", "max_food_level", "force_coop",
                "teammate_sight")


def spec_from_config(cfg):
    """Build the EnvSpec of an experiment config (cfg["env"], cfg["spec"])."""
    from core.agent_api import EnvSpec
    env = cfg["env"]
    s = dict(cfg["spec"])
    n = int(s.get("num_teammates", 3))
    if env == "pursuit":
        from env.pursuit.local_obs import obs_dim
        from env.pursuit.teammates.handcoded import TEAMMATE_VIEWS
        view = s.get("teammate_view", "global")                # design doc 3, section 1.0 (2026-12-08)
        assert view in TEAMMATE_VIEWS, view
        return EnvSpec(env=env, world_size=tuple(s["world_size"]), view_radius=s["view_radius"], num_teammates=n,
                       num_actions=4, obs_dim=obs_dim(n), max_steps=s["max_steps"], gamma=s["gamma"],
                       state_dim=2 * (n + 2), params={} if view == "global" else {"teammate_view": view})
    if env == "lbf":
        from env.lbf.local_obs import obs_dim
        from env.lbf.state import key_len
        params = {k: s[k] for k in LBF_ENV_KEYS}
        params["sort_food"] = bool(s.get("sort_food", False))     # teammate-model input option (not an env rule)
        return EnvSpec(env=env, world_size=tuple(s["world_size"]), view_radius=s["view_radius"], num_teammates=n,
                       num_actions=6, obs_dim=obs_dim(n, params["num_food"]), max_steps=s["max_steps"],
                       gamma=s["gamma"], state_dim=key_len(n + 1, params["num_food"]), params=params)
    if env in CMU_ENVS:
        from env.cmu import layouts
        from env.cmu.local_obs import obs_dim
        lay = layouts.load(env)
        n = len(layouts.goals(lay)) - 1                      # one agent per exit (TEAMSTER cmu.create)
        assert int(s.get("num_teammates", n)) == n, f"{env} has {n} teammates"
        return EnvSpec(env=env, world_size=tuple(lay.shape), view_radius=s["view_radius"], num_teammates=n,
                       num_actions=5, obs_dim=obs_dim(n), max_steps=s["max_steps"], gamma=s["gamma"],
                       state_dim=2 * (n + 1), params={"layout": env})
    raise ValueError(env)


def pursuit_teammate_view(spec):
    """(view, radius) of the hand-coded Pursuit teammates: global unless spec.teammate_view says otherwise;
    a local teammate sees the ad hoc agent's window."""
    return spec.params.get("teammate_view", "global"), spec.view_radius


class _StatefulSeatPolicy:
    """Seat policy of a teammate with memory: one call per real step; reset() at episode start."""

    def __init__(self, agent, world_size, num_actions, from_key):
        self.agent, self.ws, self.A, self.from_key = agent, world_size, num_actions, from_key

    def reset(self):
        self.agent.reset()

    def __call__(self, key, rng):
        s = self.from_key(key, self.ws)
        a = int(rng.choice(self.A, p=self.agent.policy(s)))
        self.agent.observe(s, a)
        return a


def make_env(spec, team, seed):
    """One environment = one team; `team` is the tuple of real teammate types by teammate index."""
    if spec.env == "pursuit":
        from env.pursuit.aht_env import AHTPursuitEnv
        return AHTPursuitEnv(team, world_size=spec.world_size, view_radius=spec.view_radius,
                             max_steps=spec.max_steps, seed=seed, teammate_view=pursuit_teammate_view(spec)[0])
    if spec.env == "lbf":
        from env.lbf.aht_env import AHTLbfEnv
        return AHTLbfEnv(team, world_size=spec.world_size, view_radius=spec.view_radius,
                         max_steps=spec.max_steps, seed=seed, **{k: spec.params[k] for k in LBF_ENV_KEYS})
    if spec.env in CMU_ENVS:
        from env.cmu.aht_env import AHTCmuEnv
        return AHTCmuEnv(team, layout=spec.params["layout"], view_radius=spec.view_radius, max_steps=spec.max_steps,
                         seed=seed)
    raise ValueError(spec.env)


def make_seat_policy(spec, type_name):
    """Hand-coded teammate of type `type_name` in the ad hoc agent's seat: (key, rng) -> action."""
    if spec.env == "pursuit":
        from env.pursuit.state import PursuitState
        from env.pursuit.teammates.handcoded import make_teammate
        agent = make_teammate(type_name, 0, spec.world_size, *pursuit_teammate_view(spec))
        ws = spec.world_size
        if agent.stateful:
            return _StatefulSeatPolicy(agent, ws, 4, PursuitState.from_key)
        return lambda key, rng: int(rng.choice(4, p=agent.policy(PursuitState.from_key(key, ws))))
    if spec.env == "lbf":
        from env.lbf.state import LbfState
        from env.lbf.teammates import make_teammate
        agent = make_teammate(type_name, 0, sight=spec.params["teammate_sight"])
        ws, nf = spec.world_size, spec.params["num_food"]
        return lambda key, rng: int(rng.choice(6, p=agent.policy(LbfState.from_key(key, ws, nf))))
    if spec.env in CMU_ENVS:
        from env.cmu import layouts
        from env.cmu.teammates import make_teammate
        lay = layouts.load(spec.params["layout"])
        agent = make_teammate(type_name, 0, lay, layouts.goals(lay), layouts.obstacles(lay))
        return lambda key, rng: int(rng.choice(5, p=agent.policy([(key[2 * i], key[2 * i + 1])
                                                                   for i in range(len(key) // 2)])))
    raise ValueError(spec.env)


def state_vector(spec, key):
    """Full state as a float32 vector with entries roughly in [0, 1]."""
    if spec.env == "pursuit":
        scale = np.array(list(spec.world_size) * (spec.num_teammates + 2), dtype=np.float32) - 1.0
        return np.asarray(key, dtype=np.float32) / scale
    if spec.env == "lbf":
        from env.lbf.state import state_vector as lbf_vec
        return lbf_vec(key, spec.world_size, spec.num_teammates + 1, spec.params["num_food"])
    if spec.env in CMU_ENVS:
        rows, cols = spec.world_size
        scale = np.array([cols - 1, rows - 1] * (spec.num_teammates + 1), dtype=np.float32)
        return np.asarray(key, dtype=np.float32) / scale
    raise ValueError(spec.env)
