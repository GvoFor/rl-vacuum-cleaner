import numpy as np
from pygame import Rect
from constants import AGENT_R, DIRT_R_MAX, DIRT_R_MIN
from core import State, AgentState, DirtState, Action
from utils import circle_rect_collision, circle_inside_circle_collision

class Map:
    def __init__(self, boundaries: Rect, static: bool = False):
        self.boundaries = boundaries
        self.static = static
        self.obstacles = []
        self.dirt = self._get_initial_dirt_state()
        self.agent = self._get_initial_agent_state()

    def _get_random_dirt_state(self) -> DirtState:
        r = DIRT_R_MIN + np.random.random() * (DIRT_R_MAX - DIRT_R_MIN)
        x = 2 * r + np.random.random() * (self.boundaries.w - 4 * r)
        y = 2 * r + np.random.random() * (self.boundaries.h - 4 * r)
        return DirtState(x, y, r)

    def _get_static_dirt_state(self) -> DirtState:
        return DirtState(self.boundaries.centerx, self.boundaries.centery, DIRT_R_MIN)

    def _get_initial_dirt_state(self) -> DirtState:
        return self._get_static_dirt_state() if self.static else self._get_random_dirt_state()

    def respawn_dirt(self) -> DirtState:
        self.dirt = self._get_initial_dirt_state()
        return self.dirt

    def is_agent_touch_dirt(self, agent: AgentState) -> bool:
        return circle_inside_circle_collision(
            self.dirt.x, self.dirt.y, self.dirt.r,
            agent.x, agent.y, agent.r,
        )

    def is_agent_touch_obstacle(self, agent: AgentState) -> bool:
        return any(circle_rect_collision(
            agent.x, agent.y, agent.r,
            obstacle.x, obstacle.y, obstacle.w, obstacle.h,
        ) for obstacle in self.obstacles)

    def _get_random_agent_state(self) -> AgentState:
        while True:
            x = 2 * AGENT_R + np.random.random() * (self.boundaries.w - 4 * AGENT_R)
            y = 2 * AGENT_R + np.random.random() * (self.boundaries.h - 4 * AGENT_R)
            theta = np.atan2(self.boundaries.centery - y, self.boundaries.centerx - x) \
                    + (np.random.random() * 2 - 1) * 0.25 * np.pi
            agent = AgentState(x, y, theta)
            is_valid_position = not (self.is_agent_touch_obstacle(agent) or self.is_agent_touch_dirt(agent))
            if is_valid_position: return agent

    def _get_static_agent_state(self) -> AgentState:
        # left-bottom corner, looking upward
        # x = 2 * AGENT_R
        # y = self.boundaries.bottom - 2 * AGENT_R
        # theta = -np.pi / 2.0
        sign = np.random.choice([-1, -0.5, 0, 0.5, 1])
        x = self.boundaries.centerx + sign * AGENT_R * 10
        y = self.boundaries.centery
        theta = 0
        return AgentState(x, y, theta)

    def _get_initial_agent_state(self) -> AgentState:
        return self._get_static_agent_state() if self.static else self._get_random_agent_state()

    def respawn_agent(self) -> AgentState:
        self.agent = self._get_initial_agent_state()
        return self.agent

    def get_next_state(self) -> State:
        pass

    def set_state(self, state: State):
        pass

    def get_next_agent_state(self, action: Action, dt: float) -> AgentState:
        x, y, theta, r, max_speed, max_turn_angle = self.agent.as_tuple()
        move_by, turn_by = action.as_tuple()
        next_theta = theta + turn_by * max_turn_angle * dt
        next_x = x + np.cos(next_theta) * move_by * max_speed * dt
        next_y = y + np.sin(next_theta) * move_by * max_speed * dt
        next_x = np.clip(next_x, self.boundaries.left + r, self.boundaries.right - r)
        next_y = np.clip(next_y, self.boundaries.top + r, self.boundaries.bottom - r)
        return AgentState(next_x, next_y, next_theta)

    def set_agent_state(self, state: AgentState):
        self.agent = state

    def reset(self) -> State:
        self.respawn_dirt()
        self.respawn_agent()
        return State(self.agent, self.dirt)

    def state_into_numpy(self, state: State) -> np.ndarray:
        agent_x = (state.agent.x - self.boundaries.x) / self.boundaries.w
        agent_y = (state.agent.y - self.boundaries.y) / self.boundaries.h
        agent_theta = state.agent.theta / (2.0 * np.pi)
        dirt_x = (state.dirt.x - self.boundaries.x) / self.boundaries.w
        dirt_y = (state.dirt.y - self.boundaries.y) / self.boundaries.h
        # return np.array([agent_x, agent_y, agent_theta, dirt_x, dirt_y])
        # return np.array([dirt_x - agent_x])
        return np.array([agent_x, dirt_x])