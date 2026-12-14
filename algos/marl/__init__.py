"""MARL teammate pool for the zero-shot protocol M (design doc 3, section 1.0, 2026-12-08).

pursuit_batch  batched true Pursuit (all predators are learners), torch
nets           recurrent / feed-forward agents, VDN and QMIX mixers, critics
value_based    IQL, VDN, QMIX (PyMARL-style episode replay, double Q, target network)
ppo            IPPO, MAPPO (recurrent actors, full-episode GAE)
train          command line: one run = one algorithm x one seed, checkpoints for the pool
"""
