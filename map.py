import numpy as np
from numpy.random import random, choice
from constants import AGENT_R, DIRT_R, OBSTACLE_R, OBSTACLE_X, OBSTACLE_Y
from core import State, AgentState, DirtState, Action, ObstacleState, MovingObstacleState
from utils import circle_inside_circle_collision, circle_touch_circle_collision


class Map:
    def __init__(self, width: float, height: float, scenario: str):
        self.w, self.h = width, height
        self.max_distance = np.sqrt(width ** 2 + height ** 2)
        self.scenario = scenario
        self.obstacle = None if scenario == 'easy' else ObstacleState()
        self.moving_obstacle = self._get_random_moving_obstacle_state()
        self.dirt = self._get_random_dirt_state()
        self.agent = self._get_random_agent_state()

    def _get_random_moving_obstacle_state(self) -> MovingObstacleState | None:
        if self.scenario != 'hard':
            return None
        orbit_theta = random() * 2 * np.pi
        obstacle = MovingObstacleState(orbit_theta)
        obstacle.angular_speed *= choice([-1, 1])
        return obstacle

    def respawn_moving_obstacle(self) -> MovingObstacleState:
        self.moving_obstacle = self._get_random_moving_obstacle_state()
        return self.moving_obstacle

    def _get_random_dirt_state(self) -> DirtState:
        if self.scenario == 'easy':
            x = 2 * DIRT_R + random() * (self.w - 4 * DIRT_R)
            y = 2 * DIRT_R + random() * (self.h - 4 * DIRT_R)
        else:
            available_space = min(self.w, self.h) / 2 - OBSTACLE_R - 4 * DIRT_R
            orbit_r = OBSTACLE_R + 2 * DIRT_R + random() * available_space
            orbit_theta = 2 * np.pi * random()
            x = OBSTACLE_X + orbit_r * np.cos(orbit_theta)
            y = OBSTACLE_Y + orbit_r * np.sin(orbit_theta)

        return DirtState(x, y)

    def respawn_dirt(self) -> DirtState:
        self.dirt = self._get_random_dirt_state()
        return self.dirt

    def _is_agent_touch_dirt(self, agent: AgentState) -> bool:
        return circle_inside_circle_collision(
            self.dirt.x, self.dirt.y, self.dirt.r,
            agent.x, agent.y, agent.r,
        )

    @staticmethod
    def _is_agent_colliding_obstacle(agent: AgentState, obstacle: ObstacleState | MovingObstacleState | None) -> bool:
        if obstacle is not None:
            return circle_touch_circle_collision(
                agent.x, agent.y, agent.r,
                obstacle.x, obstacle.y, obstacle.r,
            )
        return False

    def _is_agent_colliding_any_obstacle(self, agent: AgentState) -> bool:
        return self._is_agent_colliding_obstacle(agent, self.obstacle) \
            or self._is_agent_colliding_obstacle(agent, self.moving_obstacle)

    def _get_random_agent_state(self) -> AgentState:
        while True:
            x = 2 * AGENT_R + random() * (self.w - 4 * AGENT_R)
            y = 2 * AGENT_R + random() * (self.h - 4 * AGENT_R)
            theta = np.atan2(self.h/2 - y, self.w/2 - x) \
                    + (random() * 2 - 1) * 0.25 * np.pi
            agent = AgentState(x, y, theta)
            is_valid_position = not (self._is_agent_touch_dirt(agent) or self._is_agent_colliding_any_obstacle(agent))
            if is_valid_position: return agent

    def respawn_agent(self) -> AgentState:
        self.agent = self._get_random_agent_state()
        return self.agent

    def _get_next_agent_state(self, action: Action, dt: float) -> AgentState:
        x, y, theta, r, max_speed, max_turn_angle = self.agent.as_tuple()
        move_by, turn_by = action.as_tuple()
        next_theta = (theta + turn_by * max_turn_angle * dt) % (2 * np.pi)
        next_x = x + np.cos(next_theta) * move_by * max_speed * dt
        next_y = y + np.sin(next_theta) * move_by * max_speed * dt
        next_x = np.clip(next_x, r, self.w - r)
        next_y = np.clip(next_y, r, self.h - r)
        return AgentState(next_x, next_y, next_theta)

    def _get_next_moving_obstacle_state(self, dt: float) -> MovingObstacleState | None:
        if self.moving_obstacle is None:
            return None
        _, _, r, orbit_theta, orbit_r, angular_speed = self.moving_obstacle.as_tuple()
        next_orbit_theta = (orbit_theta + angular_speed * dt) % (2 * np.pi)
        return MovingObstacleState(next_orbit_theta, r, orbit_r, angular_speed)

    def get_next_state(self, action: Action, dt: float) -> tuple[State, bool, bool]:
        next_agent_state = self._get_next_agent_state(action, dt)
        next_moving_obstacle_state = self._get_next_moving_obstacle_state(dt)
        next_obstacle_state = self.obstacle

        is_colliding_moving_obstacle = self._is_agent_colliding_obstacle(next_agent_state, next_moving_obstacle_state)
        is_colliding_obstacle = self._is_agent_colliding_obstacle(next_agent_state, next_obstacle_state)
        was_collision = is_colliding_moving_obstacle or is_colliding_obstacle
        # For now collision => env.reset() , so no need to resolve collisions

        next_dirt_state = self.dirt
        dirt_was_cleaned = self._is_agent_touch_dirt(next_agent_state)
        if dirt_was_cleaned:
            next_dirt_state = self._get_random_dirt_state()

        return State(next_agent_state, next_dirt_state, next_obstacle_state, next_moving_obstacle_state), was_collision, dirt_was_cleaned

    def get_state(self) -> State:
        return State(self.agent, self.dirt, self.obstacle, self.moving_obstacle)

    def set_state(self, state: State):
        self.agent = state.agent
        self.dirt = state.dirt
        self.obstacle = state.obstacle
        self.moving_obstacle = state.moving_obstacle


    def reset(self) -> State:
        self.respawn_dirt()
        self.respawn_agent()
        self.respawn_moving_obstacle()
        return State(self.agent, self.dirt, self.obstacle, self.moving_obstacle)

    def get_states_n(self) -> int:
        if self.scenario == 'easy':
            return 2
        elif self.scenario == 'medium':
            return 4
        return 6

    def get_actions_n(self) -> int:
        return Action.SPACE_SIZE

    def _get_normalized_distance_and_theta_error(
        self, agent: AgentState,
        obj: DirtState | ObstacleState | MovingObstacleState | None,
        distance_between_centers: bool,
    ) -> tuple[float, float] | tuple[()]:
        if obj is None:
            return ()

        dx = obj.x - agent.x
        dy = obj.y - agent.y
        distance = np.sqrt(dx ** 2 + dy ** 2)
        if not distance_between_centers:
            distance -= obj.r + agent.r
        normalized_distance = distance / self.max_distance

        desired_theta = np.arctan2(dy, dx)
        theta_error = desired_theta - agent.theta
        theta_error = (theta_error + np.pi) % (2 * np.pi) - np.pi
        normalized_theta_error = theta_error / np.pi

        return normalized_distance, normalized_theta_error

    def state_into_numpy(self, state: State) -> np.ndarray:
        dirt_observation = self._get_normalized_distance_and_theta_error(
            state.agent, state.dirt, True
        )
        obstacle_observation = self._get_normalized_distance_and_theta_error(
            state.agent, state.obstacle, False
        )
        moving_obstacle_observation = self._get_normalized_distance_and_theta_error(
            state.agent, state.moving_obstacle, False
        )
        return np.array([*dirt_observation, *obstacle_observation, *moving_obstacle_observation])