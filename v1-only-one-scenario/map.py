import numpy as np
from constants import AGENT_R, DIRT_R
from core import State, AgentState, DirtState, Action
from utils import circle_inside_circle_collision

class Map:
    def __init__(self, width: float, height: float, static: bool = False):
        self.w, self.h = width, height
        self.max_distance = np.sqrt(width ** 2 + height ** 2)
        self.static = static
        self.dirt = self._get_initial_dirt_state()
        self.agent = self._get_initial_agent_state()

    def _get_random_dirt_state(self) -> DirtState:
        r = DIRT_R
        x = 2 * r + np.random.random() * (self.w - 4 * r)
        y = 2 * r + np.random.random() * (self.h - 4 * r)
        return DirtState(x, y, r)

    def _get_static_dirt_state(self) -> DirtState:
        return DirtState(self.w / 2, self.h / 2, DIRT_R)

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

    def is_agent_out_of_boundaries(self, agent: AgentState) -> bool:
        return agent.x - agent.r <= 0 or agent.x + agent.r >= self.w or agent.y - agent.r <= 0 or agent.y + agent.r >= self.h

    def _get_random_agent_state(self) -> AgentState:
        while True:
            x = 2 * AGENT_R + np.random.random() * (self.w - 4 * AGENT_R)
            y = 2 * AGENT_R + np.random.random() * (self.h - 4 * AGENT_R)
            theta = np.atan2(self.h/2 - y, self.w/2 - x) \
                    + (np.random.random() * 2 - 1) * 0.25 * np.pi
            agent = AgentState(x, y, theta)
            is_valid_position = not self.is_agent_touch_dirt(agent)
            if is_valid_position: return agent

    def _get_static_agent_state(self) -> AgentState:
        x = 2 * AGENT_R
        y = self.h - 2 * AGENT_R
        theta = -np.pi / 2.0
        return AgentState(x, y, theta)

    def _get_initial_agent_state(self) -> AgentState:
        return self._get_static_agent_state() if self.static else self._get_random_agent_state()

    def respawn_agent(self) -> AgentState:
        self.agent = self._get_initial_agent_state()
        return self.agent

    def get_next_agent_state(self, action: Action, dt: float) -> AgentState:
        x, y, theta, r, max_speed, max_turn_angle = self.agent.as_tuple()
        move_by, turn_by = action.as_tuple()
        next_theta = (theta + turn_by * max_turn_angle * dt) % (2 * np.pi)
        next_x = x + np.cos(next_theta) * move_by * max_speed * dt
        next_y = y + np.sin(next_theta) * move_by * max_speed * dt
        next_x = np.clip(next_x, r, self.w - r)
        next_y = np.clip(next_y, r, self.h - r)
        return AgentState(next_x, next_y, next_theta)

    def set_agent_state(self, state: AgentState):
        self.agent = state

    def set_state(self, state: State):
        self.agent = state.agent
        self.dirt = state.dirt

    def reset(self) -> State:
        self.respawn_dirt()
        self.respawn_agent()
        return State(self.agent, self.dirt)


    ACTION_SPACE_SIZE = Action.SPACE_SIZE
    STATE_SPACE_SIZE = 2

    def state_into_numpy(self, state: State) -> np.ndarray:
        dx = state.dirt.x - state.agent.x
        dy = state.dirt.y - state.agent.y
        distance = np.sqrt(dx**2 + dy**2)
        normalized_distance = distance / self.max_distance

        desired_theta = np.arctan2(dy, dx)
        theta_error = desired_theta - state.agent.theta
        theta_error = (theta_error + np.pi) % (2 * np.pi) - np.pi
        normalized_theta_error = theta_error / np.pi

        # normalized_distance_to_boundary = min(
        #     (state.agent.x - state.agent.r) / self.w,
        #     (1.0 - (state.agent.x + state.agent.r)) / self.w,
        #     (state.agent.y - state.agent.r) / self.h,
        #     (1.0 - (state.agent.y + state.agent.r)) / self.h,
        # )

        return np.array([normalized_distance, normalized_theta_error])