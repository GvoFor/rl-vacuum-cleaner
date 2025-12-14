import numpy as np

from map import Map
from pygame import Rect, Vector2
from core import State, Action
from constants import AGENT_R, COLLIDE_WITH_OBSTACLE_REWARD

class Environment:
    def __init__(self, boundaries: Rect, max_steps: int = None, static: bool = False):
        self.map = Map(boundaries, static)
        self.max_steps = max_steps
        self.step_counter = 0
        self.episode_counter = 0

    def reset(self) -> tuple[State, np.ndarray]:
        self.step_counter = 0
        self.episode_counter += 1
        state = self.map.reset()
        return state, self.map.state_into_numpy(state)

    # def _is_state_terminal(self, state: State) -> bool:
    #     return self.map.is_agent_touch_obstacle(state.agent)

    def step(self, action: Action, dt: float, frames_to_skip: int = 0) -> tuple[State, np.ndarray, float, bool, bool]:
        self.step_counter += 1
        state, reward, done, truncated = self._step(action, dt)

        counter = 1
        for i in range(frames_to_skip):
            if done or truncated:
                break

            state, r, done, truncated = self._step(action, dt)
            reward += r
            counter += 1

        return state, self.map.state_into_numpy(state), reward / counter, done, truncated

    def _step(self, action: Action, dt: float) -> tuple[State, float, bool, bool]:
        next_agent_state = self.map.get_next_agent_state(action, dt)

        done = False
        truncated = False

        dist = abs(self.map.dirt.x - next_agent_state.x) / self.map.boundaries.w
        reward = (1.0 - dist)

        # reward -= 0.01

        # self.step_counter += 1
        if self.max_steps is not None and self.step_counter >= self.max_steps:
            truncated = True

        # Если доехали очень близко (например, < 1% карты) — считаем победой
        # print(dist)
        # if dist < 0.05:
        #     reward += 1.0  # Бонус за финиш
            # done = True
        if dist > 0.45:
            reward -= 20.0  # Штраф за косание стены
            done = True

        self.map.set_agent_state(next_agent_state)

        next_state = State(next_agent_state, self.map.dirt)
        return next_state, reward, done, truncated

        # reward = action.move_by * dt * (10 if action.move_by > 0 else 3) + \
        #     -abs(action.turn_by) * dt

        # next_dirt_state = self.map.dirt
        # if self.map.is_agent_touch_dirt(next_agent_state):
        #     next_dirt_state = self.map.respawn_dirt()
        #     reward += state.dirt_state.r # Reward is equal to dirt radius for now
        #
        # # Reward based on distance to dirt
        # agent_pos = Vector2(state.agent_state.x, state.agent_state.y)
        # dirt_pos = Vector2(state.dirt_state.x, state.dirt_state.y)
        # dirt_direction = dirt_pos - agent_pos
        # dist, phi = dirt_direction.as_polar()
        # if dist <= AGENT_R * 3:
        #     reward += 0.1 / max(dist, state.dirt_state.r)

        # # Reward based on movement direction
        # movement_direction = Vector2.from_polar((1, np.rad2deg(state.agent_state.theta)))
        # similarity = movement_direction.dot(dirt_direction) / dist
        # reward += similarity * 2 * dt

        # next_state = State(next_agent_state, next_dirt_state)
        # done = self._is_state_terminal(next_state)
        # if done:
        #     reward += COLLIDE_WITH_OBSTACLE_REWARD # Here we assume, that terminal state == collision with obstacle
        #
        # self.step_counter += 1
        # if self.max_steps is not None and self.step_counter >= self.max_steps:
        #     done = True # truncated

        # return next_state, reward, done