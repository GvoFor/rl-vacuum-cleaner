# Vacuum Cleaner

This is my RL project, where I'm trying to create
my own environment (a room to clean) and train
an agent (a vacuum cleaner) that will learn to clean the room.

# Environment

There is 3 scenarios: `easy`, `medium` and `hard`.

`easy` scenario represents an empty room, where only one agent and
one dirt at a time. The goal of agent it to learn to collect the dirt.

`medium` (as well as `hard`) scenario additionally adds a static obstacle
in the middle of the room and `hard` -- adds a moving obstacle that
spinning around static one. Here the goal of agent also to learn to collect
the dirt, but avoiding collision with obstacles.

Agent represented as a circle with radius `r`, center coordinates `x`, `y`,
moving direction angle `theta`, and values `max_speed` and `max_turn_angle`.
And the update of its state is `new_theta = theta + turn_by * max_turn_angle * dt`,
`new_x = x + move_by * max_speed * dt * cos(new_theta)`,
`new_y = y + move_by * max_speed * dt * sin(new_theta)`,
there `(move_by, turn_by)` are described in [Actions](#actions) chapter.

For more details check the code of environment, that is in
[`environment.py`](./environment.py) and [`map.py`](./map.py) files.
The `map.py` is responsible for storing and updating
the state (as well as aggregating state into observation)
and the `environment.py` is responsible for reward shaping and handles
transitions by step.


# Actions

The is only one action, but it consists of two continuous coordinates
`(move_by, turn_by)`, which values are in range `[-1, 1]`, and they represent
how far to move an agent, and how big turning angle is with respect to
some maximum values (`max_speed` and `max_turning_angle`).

For example, if `max_speed=100.0`, `max_turning_angle=pi/6` and
`Action=(move_by=-0.5, turn_by=1.0)` then agent will firstly
be turned by `pi/6` radians relative to its current looking direction
and then will be moved by `50.0` units backward (opposite of looking direction).


# Observations

In `easy` scenario there is 2 observations agent has:
1. normalized distance to target (dirt);
2. normalized theta error (differance between target and actual thetas)

In `medium` and `hard` scenarios same observations are used for
additional obstacles, so for `meduim` there are 4 observations and
for `hard` -- 6 observations.

You can find these calculations in `state_into_numpy(...)` function of
[`map.py`](./map.py) file.


# Reward shaping

First, we punish agent for any action he does, so he acts rationally:
1. Strong penalty if it is turning: `reward -= abs(turn_by)`;
2. Weak penalty if it is moving towards (`move_by > 0`): `reward -=  move_by * 0.1`;
3. Week (but a bit stronger) penalty if it is moving backwards (`move_by < 0`): `reward -= -move_by * 0.2`.

Then we help the agent to find the dirt:
1. `reward += 1.0 - normilized_distance_to_dirt` -- the less the distance, the larger reward
2. `reward += similarity * move_by` -- the more similar agent moving direction and direction to target, the larger reward
3. When collect dirt: `reward += 100.0`.

Similar rewards are used to guide agent to avoid obstacles
in `medium` and `hard` scenarios.

You can find the code of reward shaping in `_step(...)` function of
[`environment.py`](./environment.py) file.


# Training

To train the agent I used DDPG algorithm with
Gaussian noise and replay buffer being added.
Also while collecting data (agent explores environment) I'm using
technic known as "frame skipping", so `state` and `next_state` are
not almost the same (due to small `dt` being used in updates)
and training is much efficient.

The code is in function `train(...)` of [`agent.py`](./agent.py) file.