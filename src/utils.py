import numpy as np

class OrnsteinUhlenbeckNoise:
    def __init__(self, size: int, decay_rate: float):
        self.theta, self.dt, self.sigma = 0.05, 0.01, 0.1
        self.decay_rate = decay_rate
        self.mu = np.zeros(size)
        self.x_prev = np.zeros(size)

    def reset(self):
        self.x_prev = np.zeros_like(self.mu)

    def decay(self):
        self.sigma = max(self.decay_rate * self.sigma, 0.000001)
        self.x_prev *= self.decay_rate # moving toward mu=0

    def __call__(self):
        x = self.x_prev + self.theta * (self.mu - self.x_prev) * self.dt + \
            self.sigma * np.sqrt(self.dt) * np.random.normal(size=self.mu.shape)
        self.x_prev = x
        return x


class GaussianNoise:
    def __init__(self, sigma: float, size: int, decay_rate: float):
        self.sigma = sigma
        self.size = size
        self.decay_rate = decay_rate

    def reset(self):
        pass

    def __call__(self):
        if self.sigma < 1e-6:
            return np.zeros(self.size)
        return np.random.normal(0, self.sigma, self.size)

    def decay(self):
        self.sigma *= self.decay_rate

class ReplayBuffer:
    def __init__(self, max_size: int, states_n: int, actions_n: int):
        self.mem_size = max_size
        self.mem_cntr = 0
        self.state_memory = np.zeros((self.mem_size, states_n))
        self.new_state_memory = np.zeros((self.mem_size, states_n))
        self.action_memory = np.zeros((self.mem_size, actions_n))
        self.reward_memory = np.zeros(self.mem_size)
        self.done_mask_memory = np.zeros(self.mem_size)

    def store_transition(self, state, action, reward, state_, done: bool):
        index = self.mem_cntr % self.mem_size
        self.state_memory[index] = state
        self.new_state_memory[index] = state_
        self.action_memory[index] = action
        self.reward_memory[index] = reward
        self.done_mask_memory[index] = 0.0 if done else 1.0
        self.mem_cntr += 1

    def sample_buffer(self, batch_size):
        max_mem = min(self.mem_cntr, self.mem_size)

        batch = np.random.choice(max_mem, batch_size)

        states = self.state_memory[batch]
        actions = self.action_memory[batch]
        rewards = self.reward_memory[batch]
        states_ = self.new_state_memory[batch]
        done_mask = self.done_mask_memory[batch]

        return states, actions, rewards, states_, done_mask

def circle_rect_collision(cx: float, cy: float, cr: float, rx: float, ry: float, rw: float, rh: float):
    closest_x = max(rx, min(cx, rx + rw))
    closest_y = max(ry, min(cy, ry + rh))

    dx = cx - closest_x
    dy = cy - closest_y

    return dx**2 + dy**2 < cr**2

def circle_inside_circle_collision(c1x: float, c1y: float, c1r: float, c2x: float, c2y: float, c2r: float):
    dx = c1x - c2x
    dy = c1y - c2y
    return dx**2 + dy**2 < (c2r - c1r)**2