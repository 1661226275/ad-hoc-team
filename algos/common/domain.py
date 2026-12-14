"""Domain interface (LBF plan of 2026-11-28, section 3.1): everything our method and TEAMSTER need to know about
an environment beyond the framework's registry (env/registry.py).

    make_domain(spec) -> PursuitDomain | LbfDomain
      env, N, num_agents, num_actions, key_len   sizes; key = flat integer state tuple
      phi_dim, vphi_dim, feat_scale               input sizes of the teammate models / V_G, and the scale our
                                                  networks apply to them (Pursuit: integer offsets x 1/(w//2);
                                                  LBF: features already in [-1, 1], scale 1)
      vis_index                                   positions of the teammates' visibility flags in the local obs
      fast_sim()                                  new numpy simulator with its own caches (FastSim / LbfFastSim):
                                                  teammate_features(key, n), value_features(key), is_terminal(key),
                                                  num_actions, ... (also under the Pursuit names rel_agent /
                                                  rel_prey)
      teammate_features(key, n), value_features(key), local_obs(key), is_terminal(key)
      train_reward(tr)                            reward on the planner's scale (Pursuit 1[capture]; LBF the
                                                  environment reward, already in [0, 1])
      env_model(cfg, sample, seed, stale_cache)   trainable environment model (replay_fit / frozen / snapshot)
      torch_sim(device)                           batched torch simulator (TorchPursuitSim / TorchLbfSim)

The Pursuit implementation only delegates to the existing code (FastSim, PursuitEnvModel, TorchPursuitSim,
local_obs_from_key), so Pursuit runs are bit-identical to the code before the port.
"""


CMU_ENVS = ("ntu", "isr", "pentagon")


def make_domain(spec):
    if spec.env == "pursuit":
        return PursuitDomain(spec)
    if spec.env == "lbf":
        return LbfDomain(spec)
    if spec.env in CMU_ENVS:
        return CmuDomain(spec)
    raise ValueError(spec.env)


class _Domain:

    def __init__(self, spec):
        self.spec = spec
        self.world_size = tuple(int(v) for v in spec.world_size)
        self.view_radius = int(spec.view_radius)
        self.N = int(spec.num_teammates)
        self.num_agents = self.N + 1
        self.fs = self.fast_sim()

    def teammate_features(self, key, n):
        return self.fs.teammate_features(key, n)

    def value_features(self, key):
        return self.fs.value_features(key)

    def is_terminal(self, key):
        return self.fs.is_terminal(key)


class PursuitDomain(_Domain):
    env = "pursuit"
    num_actions = 4
    key_len = 10
    phi_dim = vphi_dim = 8

    def __init__(self, spec):
        super().__init__(spec)
        self.feat_scale = 1.0 / (self.world_size[0] // 2)
        self.vis_index = [2 + 3 * n for n in range(self.N)]

    def fast_sim(self):
        from algos.common.fastsim import FastSim
        return FastSim(self.world_size)

    def local_obs(self, key):
        from env.pursuit.local_obs import local_obs_from_key
        return local_obs_from_key(key, self.world_size, self.view_radius)

    def train_reward(self, tr):
        return 1.0 if tr.terminated else 0.0

    def env_model(self, cfg, sample, seed, stale_cache=False):
        from algos.common.env_model import PursuitEnvModel
        return PursuitEnvModel(self.world_size, lr=cfg["lr"], layers=cfg["env_layers"], batch_size=cfg["batch_size"],
                               memory_size=cfg["memory_size"], learn_reward=True, sample=sample,
                               stale_cache=stale_cache, seed=seed)

    def torch_sim(self, device):
        from algos.common.torch_sim import TorchPursuitSim
        return TorchPursuitSim(self.world_size, self.view_radius, device)


class LbfDomain(_Domain):
    env = "lbf"
    num_actions = 6

    def __init__(self, spec):
        from env.lbf.features import level_scales, phi_dim
        self.num_food = int(spec.params["num_food"])
        self.level_scale, self.food_scale = level_scales(spec.params, int(spec.num_teammates) + 1)
        self.sort_food = bool(spec.params.get("sort_food", False))     # phi option (doc 3, section 9.3, A3')
        super().__init__(spec)
        self.key_len = 3 * self.num_agents + 3 * self.num_food + 1
        self.phi_dim = self.vphi_dim = phi_dim(self.num_agents, self.num_food)
        self.feat_scale = 1.0
        self.vis_index = [3 + 4 * n for n in range(self.N)]

    def sim_params(self):
        return (self.world_size, self.num_food, self.num_agents, self.view_radius, self.level_scale, self.food_scale,
                self.sort_food)

    def fast_sim(self):
        from algos.common.lbf_model import LbfFastSim
        return LbfFastSim(*self.sim_params())

    def local_obs(self, key):
        return self.fs.local_obs(key)

    def train_reward(self, tr):
        return float(tr.reward)

    def env_model(self, cfg, sample, seed, stale_cache=False):
        from algos.common.lbf_model import LbfEnvModel
        return LbfEnvModel(self.sim_params(), lr=cfg["lr"], layers=cfg["env_layers"], batch_size=cfg["batch_size"],
                           memory_size=cfg["memory_size"], sample=sample, stale_cache=stale_cache, seed=seed)

    def torch_sim(self, device):
        from algos.common.torch_lbf_sim import TorchLbfSim
        return TorchLbfSim(*self.sim_params(), device=device)


class CmuDomain(_Domain):
    """CMU navigation domains of TEAMSTER (NTU, ISR, Pentagon; algos/common/cmu_model.py)."""
    num_actions = 5

    def __init__(self, spec):
        self.env = spec.env
        super().__init__(spec)
        self.key_len = 2 * self.num_agents
        self.phi_dim = self.vphi_dim = 2 * self.num_agents
        self.feat_scale = 1.0
        self.vis_index = [2 + 3 * n for n in range(self.N)]

    def sim_params(self):
        return (self.spec.params["layout"], self.view_radius, self.num_agents)

    def fast_sim(self):
        from algos.common.cmu_model import CmuFastSim
        return CmuFastSim(*self.sim_params())

    def local_obs(self, key):
        return self.fs.local_obs(key)

    def train_reward(self, tr):
        return 1.0 if tr.terminated else 0.0

    def env_model(self, cfg, sample, seed, stale_cache=False):
        from algos.common.cmu_model import CmuEnvModel
        return CmuEnvModel(self.sim_params(), lr=cfg["lr"], layers=cfg["env_layers"], batch_size=cfg["batch_size"],
                           memory_size=cfg["memory_size"], sample=sample, stale_cache=stale_cache, seed=seed)

    def torch_sim(self, device):
        from algos.common.torch_cmu_sim import TorchCmuSim
        return TorchCmuSim(*self.sim_params(), device=device)
