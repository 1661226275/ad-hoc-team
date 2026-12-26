"""Interleaved training (ODITS-style control of protocol M, experiment zsMi; user decisions 2026-12-08).

Every training episode's team is one of the training policies drawn at random and the method is told which one (the
label) at the episode start (core/runner.py run_interleaved). The run is cut into as many blocks of T real steps as
there are training policies; `end_block` ends every block. How each method uses the labels:

  ours_z (and subclasses):  labels only group the data the way session boundaries do (user): every label has its
        own session state (teammate instances, beliefs, temporary anchors, step counters), swapped in at its
        episodes; every block end runs the method's end_session for the labels one after another (library
        integration with the usual same-type test, in label order), then every label starts a new session state.
        At a checkpoint the maintenance of every label's instances runs, then the current label is restored. The
        "first session" cases (cold-start latent, first-session exploration) apply while the library is empty, i.e.
        in block 1 and at the integration of the first label.
  teamster, plastic_policy, recbayes:  one model per label trained throughout the run, as ODITS gives its type-based
        baselines one model per training policy (Gu et al. 2022, section 5); evaluation uses the current models of
        all labels (no block-end step is needed: the label is the type).
  odits:  label-free (core/agent_api.py defaults: one long session).

`wrap(agent)` mixes the matching class into the agent built by scripts/run.py's make_agent.
"""
import numpy as np


class _LabelState:
    """Save / restore a fixed list of attributes per label. A method's subclass can add its own per-session
    attributes with a class attribute ILV_EXTRA_PER_LABEL (e.g. the belief state of a recurrent variant)."""
    _PER_LABEL = ()

    def begin_training(self, train_labels, train_orders):
        orders = ({l: o for l, o in zip(train_labels, train_orders)}
                  if not isinstance(train_orders, dict) else train_orders)
        self.begin_interleaved(train_labels, orders)

    def set_team(self, team_idx, label):
        self.set_label(label)

    def _ilv_keys(self):
        return tuple(self._PER_LABEL) + tuple(getattr(self, "ILV_EXTRA_PER_LABEL", ()))

    def _ilv_save(self):
        return {k: getattr(self, k) for k in self._ilv_keys()}

    def _ilv_load(self, d):
        for k, v in d.items():
            setattr(self, k, v)

    def _ilv_switch(self, label):
        if self._ilv_cur is not None:
            self._ilv_state[self._ilv_cur] = self._ilv_save()
        self._ilv_load(self._ilv_state[label])
        self._ilv_cur = label

    def _ilv_store_current(self):
        if self._ilv_cur is not None:
            self._ilv_state[self._ilv_cur] = self._ilv_save()


# ----------------------------------------------------------------------------------------------------------- ours_z
class OursZInterleave(_LabelState):
    """Several sessions open at once (one per label, unique session ids block * L + i). Replay records of one label
    can name the unfinalised instances of another label: those are resolved through that label's provisional
    classification, simulated with its instance models (extra rows of the entry table) and conditioned on its own
    temporary anchors (copied on demand, never fitted by another label)."""
    _PER_LABEL = ("session", "instances", "num_lib_candidates", "beliefs", "prov", "num_team_candidates",
                  "team_belief", "session_step", "progress", "_team_sim", "_team_choice", "_sess_raw", "_sess_frozen",
                  "sigma", "_lat_temp")

    @property
    def _lat_temp(self):
        return self.lat.temp

    @_lat_temp.setter
    def _lat_temp(self, v):
        self.lat.temp = v

    def begin_interleaved(self, labels, orders):
        assert not self.lib_none, "library: none is not defined for the interleaved control"
        assert not self.team_lib, "library: team is not defined for the interleaved control"
        self._ilv_labels, self._ilv_orders = list(labels), dict(orders)
        self._ilv_block = 0
        self._ilv_fresh = True
        self._ilv_open = {}                  # session id -> label, for the labels not integrated yet in this block
        self._ilv_start_block()

    def _ilv_start_block(self):
        self._ilv_state, self._ilv_cur = {}, None
        L = len(self._ilv_labels)
        self._ilv_open = {}
        for i, l in enumerate(self._ilv_labels):
            self.debug_truth = self._ilv_orders[l]
            self.begin_session(self._ilv_block * L + i)
            self._ilv_state[l] = self._ilv_save()
            self._ilv_open[self.session] = l
        self._ilv_cur = self._ilv_labels[-1]

    def _ilv_foreign(self, key):
        return any(e[0] == "I" and e[1] != self.session for e in key)

    def _ilv_load(self, d):
        super()._ilv_load(d)
        if self.lat.temp:                    # copies of other labels' anchors are re-taken from their owners
            self.lat.temp = {k: v for k, v in self.lat.temp.items() if not self._ilv_foreign(k)}

    def set_label(self, label):
        if label != self._ilv_cur:
            self._ilv_switch(label)
            self._refresh_tables()

    def end_block(self, block_idx, last):
        self._ilv_store_current()
        for l in self._ilv_labels:
            self._ilv_load(self._ilv_state[l])
            self._ilv_fresh = len(self.lib.types) == 0                         # the first integration only
            sid = self.session
            self.end_session()
            self._ilv_state[l] = self._ilv_save()
            self._ilv_open.pop(sid, None)
            self._refresh_tables()
        self._ilv_fresh = False
        self._ilv_block += 1
        if not last:
            self._ilv_start_block()
            self._refresh_tables()

    def before_checkpoint(self, pct):
        if pct == 0 or not self._ilv_open:
            return super().before_checkpoint(pct)
        cur = self._ilv_cur
        self._ilv_store_current()
        for l in self._ilv_labels:
            if l == cur:
                continue
            self._ilv_load(self._ilv_state[l])
            self._refresh_tables()
            if self.instances is not None and not (self.maintain_every and pct > 0):
                self._maintain(pct)
            self._ilv_state[l] = self._ilv_save()
        self._ilv_load(self._ilv_state[cur])
        return super().before_checkpoint(pct)

    # ---- the other open sessions
    def _ilv_other(self, sid):
        lab = self._ilv_open.get(sid) if sid != self.session else None
        return self._ilv_state.get(lab) if lab is not None else None

    def _resolve(self, eid):
        r = super()._resolve(eid)
        if r[0] == "I" and r[1] != self.session:
            st = self._ilv_other(r[1])
            if st is not None and st["instances"] is not None and st["prov"][r[2] - 1] is not None:
                return ("T", st["prov"][r[2] - 1])
        return r

    def entry_net(self, eid):
        r = self._resolve(eid)
        if r[0] == "I" and r[1] != self.session:
            return self._ilv_other(r[1])["instances"][r[2] - 1].model
        return super().entry_net(eid)

    def _temp_init(self, key):
        if self._ilv_foreign(key):
            for e in key:
                if e[0] == "I" and e[1] != self.session:
                    st = self._ilv_other(e[1])
                    if st is not None and key in st["_lat_temp"]:
                        return np.array(st["_lat_temp"][key], dtype=np.float32, copy=True)
        return super()._temp_init(key)

    def _refresh_tables(self):
        super()._refresh_tables()
        extra = []
        for sid, lab in sorted(self._ilv_open.items()):
            if sid == self.session:
                continue
            insts = self._ilv_state[lab]["instances"] if lab in self._ilv_state else None
            if insts is not None:
                extra += [(("I", sid, n + 1), inst) for n, inst in enumerate(insts)]
        if not extra:
            return
        nets = [self.lib.types[j].model.net for j in range(len(self.lib.types))]
        if self.instances is not None:
            nets += [inst.model.net for inst in self.instances]
        nets += [inst.model.net for _, inst in extra]
        self.ent_keys = list(self.ent_keys) + [e for e, _ in extra]
        self.ent_index = {e: i for i, e in enumerate(self.ent_keys)}
        if self.team_t is not None:
            self.team_t = type(self.team_t)(self.sim, nets)
        else:
            from algos.common.torch_sim import TorchTeam
            self.team_t = TorchTeam(self.sim, nets)

    def _fresh_latent(self):
        return self._ilv_fresh or self.lib_none

    def _eps(self):
        e0, e1 = self.cfg["eps_local"]
        if self._ilv_fresh:
            e0 = self.cfg["eps_first_session_start"]
        return e0 + (e1 - e0) * self.progress


# --------------------------------------------------------------------------------------------------------- teamster
class TeamsterInterleave(_LabelState):
    _PER_LABEL = ("learning", "_sim")

    def begin_interleaved(self, labels, orders):
        assert not self.team_true, "the true-team TEAMSTER variants are not run in the interleaved control"
        self._ilv_labels = list(labels)
        self._ilv_state, self._ilv_cur = {}, None
        for i, l in enumerate(self._ilv_labels):
            self._ilv_state[l] = {"learning": self.learning if i == 0 else self._new_team_model(), "_sim": None}

    def set_label(self, label):
        self._ilv_switch(label)
        self._sim = None

    def end_block(self, block_idx, last):
        self._ilv_store_current()
        self.library = [self._ilv_state[l]["learning"].frozen_nets() for l in self._ilv_labels]

    def make_eval_actor(self, condition, eval_session):
        self._ilv_store_current()
        saved_lib, saved_learning = self.library, self.learning
        models = [self._ilv_state[l]["learning"] for l in self._ilv_labels]
        self.library = [m.frozen_nets() for m in models[1:]]          # priors = the current models of all labels
        self.learning = models[0]
        try:
            return super().make_eval_actor(condition, eval_session)
        finally:
            self.library, self.learning = saved_lib, saved_learning

    def diagnostics(self):
        d = super().diagnostics()
        d["library_size"] = len(self._ilv_labels)
        return d


# --------------------------------------------------------------------------------------------------- plastic_policy
class PlasticInterleave(_LabelState):
    _PER_LABEL = ("session", "net", "target", "opt", "buffer", "recorder", "session_steps", "updates", "last_loss")

    def begin_interleaved(self, labels, orders):
        self._ilv_labels = list(labels)
        self._ilv_state, self._ilv_cur = {}, None
        for i, l in enumerate(self._ilv_labels):
            self.begin_session(i)
            self._ilv_state[l] = self._ilv_save()

    def set_label(self, label):
        self._ilv_switch(label)

    def end_block(self, block_idx, last):
        from core.nets import to_cpu_copy
        self._ilv_store_current()
        self.library = [to_cpu_copy(self._ilv_state[l]["net"]) for l in self._ilv_labels]

    def eval_candidates(self, condition, eval_session):
        from core.nets import to_cpu_copy
        from algos.plastic_policy_local.agent import RecurrentGreedyActor
        self._ilv_store_current()
        return {f"label{l}": RecurrentGreedyActor(to_cpu_copy(self._ilv_state[l]["net"])) for l in self._ilv_labels}

    def diagnostics(self):
        return {"library_size": len(self._ilv_labels), "loss_td": self.last_loss}


# --------------------------------------------------------------------------------------------------------- recbayes
class RecBayesInterleave(_LabelState):
    _PER_LABEL = ("session", "net", "opt", "segments", "rollout_len", "seg", "session_done")

    def begin_interleaved(self, labels, orders):
        self._ilv_labels = list(labels)
        self._ilv_state, self._ilv_cur = {}, None
        for i, l in enumerate(self._ilv_labels):
            self.begin_session(i)                    # trajectories[i] = class of label i
            self._ilv_state[l] = self._ilv_save()

    def set_label(self, label):
        self._ilv_switch(label)

    def end_block(self, block_idx, last):
        from core.nets import to_cpu_copy
        self._ilv_store_current()
        self.policies = [to_cpu_copy(self._ilv_state[l]["net"]) for l in self._ilv_labels]

    def make_eval_actor(self, condition, eval_session):
        from core.nets import to_cpu_copy
        from algos.recbayes.agent import RecBayesActor
        self._ilv_store_current()
        policies = [to_cpu_copy(self._ilv_state[l]["net"]) for l in self._ilv_labels]
        clf = self.classifier if self.clf_classes == len(policies) else None
        return RecBayesActor(policies, clf)

    def save_final(self, out_dir):
        if not bool(self.cfg.get("save_model", False)):
            return None
        import os
        import torch
        self._ilv_store_current()
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, "model_final.pt")
        payload = {
            "cfg": dict(self.cfg),
            "labels": list(self._ilv_labels),
            "policies": [
                {k: v.detach().cpu() for k, v in self._ilv_state[l]["net"].state_dict().items()}
                for l in self._ilv_labels
            ],
            "classifier": self.classifier.state_dict() if self.classifier is not None else None,
            "clf_classes": int(self.clf_classes),
        }
        torch.save(payload, path)
        return path


# ------------------------------------------------------------------------------------------------------------- wrap
_MIXINS = None
_CLASSES = {}


def _mixins():
    global _MIXINS
    if _MIXINS is None:
        from algos.ours.agent_z import OursZAgent
        from algos.plastic_policy_local.agent import PlasticPolicyLocalAgent
        from algos.recbayes.agent import RecBayesAgent
        from algos.teamster.agent import TeamsterAgent
        _MIXINS = [(OursZAgent, OursZInterleave), (TeamsterAgent, TeamsterInterleave),
                   (PlasticPolicyLocalAgent, PlasticInterleave), (RecBayesAgent, RecBayesInterleave)]
    return _MIXINS


def wrap(agent):
    """Give `agent` the interleaved behaviour of its method (in place); label-free methods are returned as they are."""
    for base, mixin in _mixins():
        if isinstance(agent, base):
            cls = type(agent)
            name = f"Interleaved{cls.__name__}"
            if name not in _CLASSES:
                new = type(name, (mixin, cls), {"__module__": __name__})
                globals()[name] = _CLASSES[name] = new
            agent.__class__ = _CLASSES[name]
            return agent
    return agent
