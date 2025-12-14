from numpy import ndarray, cos, sin
from constants import AGENT_R, AGENT_MAX_SPEED, AGENT_MAX_TURN_ANGLE, OBSTACLE_X, OBSTACLE_R, OBSTACLE_Y, \
    MOVING_OBSTACLE_R, MOVING_OBSTACLE_ORBIT_R, MOVING_OBSTACLE_ANGULAR_SPEED, DIRT_R

# Should be enum, but list ok for now
SCENARIOS = [
    'easy',   # no obstacles
    'medium', # one obstacle
    'hard',   # one obstacle and one moving obstacle
]

class ObstacleState:
    def __init__(self, x: float = OBSTACLE_X, y: float = OBSTACLE_Y, r: float = OBSTACLE_R):
        self.x = x
        self.y = y
        self.r = r

    def as_tuple(self):
        return self.x, self.y, self.r

    def __format__(self, format_spec):
        return f'Obstacle(x={self.x:{format_spec}}, y={self.y:{format_spec}}, r={self.r:{format_spec}})'

class MovingObstacleState:
    def __init__(
        self, orbit_theta: float,
        r: float = MOVING_OBSTACLE_R,
        orbit_r: float = MOVING_OBSTACLE_ORBIT_R,
        angular_speed: float = MOVING_OBSTACLE_ANGULAR_SPEED,
    ):
        self.r = r
        self.orbit_theta = orbit_theta
        self.x = OBSTACLE_X + orbit_r * cos(orbit_theta)
        self.y = OBSTACLE_Y + orbit_r * sin(orbit_theta)
        self.orbit_r = orbit_r
        self.angular_speed = angular_speed

    def as_tuple(self):
        return self.x, self.y, self.r, self.orbit_theta, self.orbit_r, self.angular_speed

    def __format__(self, format_spec):
        return f'MovingObstacle(x={self.x:{format_spec}}, y={self.y:{format_spec}}, r={self.r:{format_spec}})'

class DirtState:
    def __init__(self, x: float, y: float, r: float = DIRT_R):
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
    def __init__(self, agent: AgentState, dirt: DirtState, obstacle: ObstacleState = None, moving_obstacle: MovingObstacleState = None):
        self.agent = agent
        self.dirt = dirt
        self.obstacle = obstacle
        self.moving_obstacle = moving_obstacle

    def __format__(self, format_spec):
        agent_str = f'{self.agent:{format_spec}}'
        dirt_str = f'{self.dirt:{format_spec}}'
        obstacle_str = 'Obstacle=None' if self.obstacle is None else f'{self.obstacle:{format_spec}}'
        moving_obstacle_str = 'MovingObstacle=None' if self.moving_obstacle is None else f'{self.moving_obstacle:{format_spec}}'
        return f'State({agent_str}, {dirt_str}, {obstacle_str}, {moving_obstacle_str})'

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
