"""Transition and reward, ported from TEAMSTER pursuit-domain/environment/Pursuit.py.

`transition` is the body of `Pursuit.transition` with the global RNG replaced by an
explicit generator. Reward: +100 on capture, -1 otherwise (official code).
"""
from env.pursuit.state import PursuitState
from env.pursuit.utils import move, agent_directions, STAY

CAUGHT_REWARD = 100.0
STEP_REWARD = -1.0
NUM_ACTIONS = 4
STAY_ACTION = 4          # not part of any learner's action space: only the "lazy" reference uses it


def transition(pursuit_state, joint_action, rng, deterministic=False):

    action_space = agent_directions() + (STAY,)
    world_size = pursuit_state.world_size
    num_agents = len(pursuit_state.agents_positions)
    num_preys = len(pursuit_state.prey_positions)
    occupied_positions = set(pursuit_state.prey_positions) | set(pursuit_state.agents_positions)

    directions = [action_space[a] for a in joint_action]
    agents_positions = [None] * num_agents
    prey_positions = [None] * num_preys
    agent_indices = [(i, True) for i in range(num_agents)] + [(i, False) for i in range(num_preys)]

    if not deterministic:
        order = rng.permutation(len(agent_indices))
        agent_indices = [agent_indices[int(k)] for k in order]

    for i, is_agent in agent_indices:

        if is_agent:
            position = pursuit_state.agents_positions[i]
            direction = directions[i]
        else:
            position = pursuit_state.prey_positions[i]
            direction = PursuitState.move_prey_randomly(rng)

        new_position = move(position, direction, world_size)

        # If collision is detected, just go to the original position
        if new_position in occupied_positions:
            new_position = position

        occupied_positions.remove(position)
        occupied_positions.add(new_position)

        if is_agent:
            agents_positions[i] = new_position
        else:
            prey_positions[i] = new_position

    next_pursuit_state = PursuitState(tuple(agents_positions), tuple(prey_positions), world_size)
    reward = CAUGHT_REWARD if next_pursuit_state.is_terminal else STEP_REWARD

    return next_pursuit_state, reward
