import numpy as np

from map import Map
from core import State, Action

class Environment:
    def __init__(self, width: float, height: float, max_steps: int = None, static: bool = False):
        self.map = Map(width, height, static)
        self.max_steps = max_steps
        self.step_counter = 0
        self.episode_counter = 0

    def reset(self) -> tuple[State, np.ndarray]:
        self.step_counter = 0
        self.episode_counter += 1
        state = self.map.reset()
        return state, self.map.state_into_numpy(state)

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

        reward = 0.0

        # Constant penalty to show agent that speed matters
        # reward -= 0.1

        # Penalty for movement, so agent moves rationally
        reward -= abs(action.move_by) * (0.1 if action.move_by > 0 else 0.2)
        reward -= abs(action.turn_by)

        # Penalty if agent out of boundaries
        # if self.map.is_agent_out_of_boundaries(next_agent_state):
        #     reward -= 10.0

        # Reward based on distance
        dx = self.map.dirt.x - next_agent_state.x
        dy = self.map.dirt.y - next_agent_state.y
        distance = np.sqrt(dx**2 + dy**2)
        normalized_distance = distance / self.map.max_distance
        reward += 1.0 - normalized_distance

        # normalized_distance_to_boundary = min(
        #     next_agent_state.x / self.map.w,
        #     1.0 - next_agent_state.x / self.map.w,
        #     next_agent_state.y / self.map.h,
        #     1.0 - next_agent_state.y / self.map.h,
        # )
        # reward -= 0.1 * (1.0 - normalized_distance)

        # Reward based on movement direction
        theta = next_agent_state.theta
        desired_theta = np.arctan2(dy, dx)
        movement_direction = np.array([np.cos(theta), np.sin(theta)])
        desired_direction = np.array([np.cos(desired_theta), np.sin(desired_theta)])
        similarity = movement_direction.dot(desired_direction)
        reward += similarity * action.move_by
        # if similarity * action.move_by > 0:
        #     reward += similarity * action.move_by


        done = False
        truncated = False

        next_dirt_state = self.map.dirt
        if self.map.is_agent_touch_dirt(next_agent_state):
            next_dirt_state = self.map.respawn_dirt()
            reward += 100.0
            done = True

        if self.max_steps is not None and self.step_counter >= self.max_steps:
            truncated = True

        next_state = State(next_agent_state, next_dirt_state)
        self.map.set_state(next_state)
        return next_state, reward, done, truncated