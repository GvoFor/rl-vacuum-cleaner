import numpy as np

from constants import TERMINATE_ON_DIRT_CLEAN
from map import Map
from core import State, Action, SCENARIOS, AgentState


class Environment:
    def __init__(self, width: float, height: float, max_steps: int = None, scenario: str = 'easy'):
        if scenario not in SCENARIOS:
            scenario = 'easy'
            print(f'[WARNING] Scenario "{scenario}" not supported! "easy" is used.')

        self.map = Map(width, height, scenario)
        self.max_steps = max_steps
        self.step_counter = 0
        self.episode_counter = 0

    def get_states_n(self) -> int:
        return self.map.get_states_n()

    def get_actions_n(self) -> int:
        return self.map.get_actions_n()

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
        state = self.map.get_state()
        next_state, was_collision, dirt_was_cleaned = self.map.get_next_state(action, dt)
        self.map.set_state(next_state)

        reward = 0.0

        # Constant penalty to show agent that speed matters
        # reward -= 0.1

        # Penalty for movement, so agent moves rationally
        reward -= abs(action.move_by) * (0.1 if action.move_by > 0 else 0.2)
        reward -= abs(action.turn_by)

        # Reward based on distance and movement direction with respect to dirt
        normalized_distance, similarity = self._get_norm_distance_and_theta_similarity(
            next_state.agent, state.dirt.x, state.dirt.y
        )
        reward += (1.0 - normalized_distance)
        reward += similarity * action.move_by

        if state.obstacle is not None:
            # Penalty based on distance and movement direction with respect to obstacle
            normalized_distance, similarity = self._get_norm_distance_and_theta_similarity(
                next_state.agent, state.obstacle.x, state.obstacle.y
            )
            reward -= (1.0 - normalized_distance) * 0.2
            reward -= (similarity * action.move_by) * 0.1

        if state.moving_obstacle is not None:
            # Penalty based on distance and movement direction with respect to moving obstacle
            normalized_distance, similarity = self._get_norm_distance_and_theta_similarity(
                next_state.agent, state.moving_obstacle.x, state.moving_obstacle.y # maybe next_state.moving_obstacle ?
            )
            reward -= (1.0 - normalized_distance) * 0.3
            reward -= (similarity * action.move_by) * 0.1

        done = False

        if dirt_was_cleaned:
            reward += 100.0
            if TERMINATE_ON_DIRT_CLEAN:
                done = True

        if was_collision:
            reward -= 50.0
            done = True

        truncated = self.max_steps is not None and self.step_counter >= self.max_steps
        return next_state, reward, done, truncated

    def _get_norm_distance_and_theta_similarity(self, agent: AgentState, target_x: float, target_y: float) -> tuple[float, float]:
        dx = target_x - agent.x
        dy = target_y - agent.y
        distance = np.sqrt(dx ** 2 + dy ** 2)
        normalized_distance = distance / self.map.max_distance

        theta = agent.theta
        desired_theta = np.arctan2(dy, dx)
        movement_direction = np.array([np.cos(theta), np.sin(theta)])
        desired_direction = np.array([np.cos(desired_theta), np.sin(desired_theta)])
        similarity = movement_direction.dot(desired_direction)

        return normalized_distance, similarity