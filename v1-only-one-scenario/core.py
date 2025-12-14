from numpy import ndarray
from constants import AGENT_R, AGENT_MAX_SPEED, AGENT_MAX_TURN_ANGLE

class DirtState:
    def __init__(self, x: float, y: float, r: float):
        self.x = x
        self.y = y
        self.r = r

    def as_tuple(self):
        return self.x, self.y, self.r

    def __format__(self, format_spec):
        return f'Dirt(x={self.x:{format_spec}}, y={self.y:{format_spec}})'

class AgentState:
    def __init__(
        self, x: float, y: float, theta: float,
        r: float = AGENT_R,
        max_speed: float = AGENT_MAX_SPEED,
        max_turn_angle: float = AGENT_MAX_TURN_ANGLE
    ):
        self.x = x
        self.y = y
        self.theta = theta
        self.r = r
        self.max_speed = max_speed
        self.max_turn_angle = max_turn_angle

    def as_tuple(self):
        return self.x, self.y, self.theta, self.r, self.max_speed, self.max_turn_angle

    def __format__(self, format_spec):
        return f'Agent(x={self.x:{format_spec}}, y={self.y:{format_spec}}, theta={self.theta:{format_spec}})'

class State:
    def __init__(self, agent_state: AgentState, dirt_state: DirtState):
        self.agent = agent_state
        self.dirt = dirt_state

    def __format__(self, format_spec):
        return f'State({self.agent:{format_spec}}, {self.dirt:{format_spec}})'

class Action:
    SPACE_SIZE = 2

    def __init__(self, move_by: float, turn_by: float):
        self.move_by = move_by
        self.turn_by = turn_by

    def as_tuple(self):
        return self.move_by, self.turn_by

    def __format__(self, format_spec):
        return f'Action(move_by={self.move_by:{format_spec}}, turn_by={self.turn_by:{format_spec}})'

    @staticmethod
    def from_numpy(action: ndarray):
        if len(action) != Action.SPACE_SIZE:
            raise ValueError(f'Action space size is {Action.SPACE_SIZE}, but {len(action)}-d action was passed!')
        return Action(action[0], action[1])
