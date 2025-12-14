import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as func
import torch.optim as optim
import os

from utils import ReplayBuffer, GaussianNoise
from constants import MU_FC1, MU_FC2, Q_FC1_S, Q_FC1_A, Q_FC2, \
    LR_MU, LR_Q, GAMMA, TAU, BUFFER_LIMIT, BATCH_SIZE, \
    NOISE_SIGMA, NOISE_DECAY_RATE

class MuNet(nn.Module):
    def __init__(self, states_n: int, actions_n: int, fc1: int, fc2: int):
        super(MuNet, self).__init__()
        self.fc1 = nn.Linear(states_n, fc1)
        self.fc2 = nn.Linear(fc1, fc2)
        self.fc_out = nn.Linear(fc2, actions_n)

    def forward(self, x: torch.Tensor):
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        mu = torch.tanh(self.fc_out(x))
        return mu


class QNet(nn.Module):
    def __init__(self, states_n: int, actions_n: int, fc1_s: int, fc1_a: int, fc2: int):
        super(QNet, self).__init__()
        self.fc1_s = nn.Linear(states_n, fc1_s)
        self.fc1_a = nn.Linear(actions_n, fc1_a)
        self.fc2 = nn.Linear(fc1_s + fc1_a, fc2)
        self.fc_out = nn.Linear(fc2, 1)

    def forward(self, x: torch.Tensor, a: torch.Tensor):
        h1_s = torch.tanh(self.fc1_s(x))
        h1_a = torch.tanh(self.fc1_a(a))
        cat = torch.cat([h1_s, h1_a], dim=1)
        h2 = torch.tanh(self.fc2(cat))
        q = self.fc_out(h2)
        return q

class Agent:
    def __init__(
        self,
        states_n: int,
        actions_n: int,
        lr_mu: float = LR_MU,
        lr_q: float = LR_Q,
        gamma: float = GAMMA,
        tau: float = TAU,
        buffer_limit: int = BUFFER_LIMIT,
        batch_size: int = BATCH_SIZE,
        noise_sigma: float | None = NOISE_SIGMA,
        noise_decay_rate: float = NOISE_DECAY_RATE,
    ):
        self.memory = ReplayBuffer(buffer_limit, states_n, actions_n)

        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size

        self.q, self.q_target = QNet(states_n, actions_n, Q_FC1_S, Q_FC1_A, Q_FC2), QNet(states_n, actions_n, Q_FC1_S, Q_FC1_A, Q_FC2)
        self.q_target.load_state_dict(self.q.state_dict())
        self.mu, self.mu_target = MuNet(states_n, actions_n, MU_FC1, MU_FC2), MuNet(states_n, actions_n, MU_FC1, MU_FC2)
        self.mu_target.load_state_dict(self.mu.state_dict())

        self.lr_mu = lr_mu
        self.lr_q = lr_q
        self.mu_optimizer = optim.Adam(self.mu.parameters(), lr=lr_mu)
        self.q_optimizer = optim.Adam(self.q.parameters(), lr=lr_q)
        self.noise = GaussianNoise(noise_sigma, actions_n, noise_decay_rate)

    def remember(self, state: np.ndarray, action: np.ndarray, reward: float, next_state: np.ndarray, done: bool):
        self.memory.store_transition(state, action, reward, next_state, done)

    def choose_action(self, state: np.ndarray) -> np.ndarray:
        s = torch.from_numpy(state).float()
        a = self.mu(s).detach().numpy()
        a = np.clip(a + self.noise(), -1.0, 1.0)
        return a

    def evaluate_q(self, state: np.ndarray, action: np.ndarray) -> float:
        s = torch.from_numpy(state).float().unsqueeze(0)
        a = torch.from_numpy(action).float().unsqueeze(0)
        q = self.q(s, a).detach().numpy().squeeze(0)
        return q[0]

    def decay_noise(self):
        self.noise.decay()

    def save(self, path: str = '.\\models', i: int = 0):
        if not os.path.exists(path): os.mkdir(path)
        torch.save(self.mu.state_dict(), os.path.join(path, f'actor{i}.mdl'))
        torch.save(self.q.state_dict(), os.path.join(path, f'critic{i}.mdl'))

    def load(self, path: str = '.\\models', i: int = 0):
        actor_state_dict = torch.load(os.path.join(path, f'actor{i}.mdl'))
        critic_state_dict = torch.load(os.path.join(path, f'critic{i}.mdl'))
        self.mu.load_state_dict(actor_state_dict)
        self.q.load_state_dict(critic_state_dict)
        self.mu_target.load_state_dict(actor_state_dict)
        self.q_target.load_state_dict(critic_state_dict)
        self.mu_optimizer = torch.optim.Adam(self.mu.parameters(), lr=self.lr_mu)
        self.q_optimizer = torch.optim.Adam(self.q.parameters(), lr=self.lr_q)

    def _sample_memory_buffer(self):
        states, actions, rewards, next_states, dones = self.memory.sample_buffer(self.batch_size)
        states = torch.from_numpy(states).float()
        actions = torch.from_numpy(actions).float()
        rewards = torch.from_numpy(rewards).float().reshape(-1, 1)
        next_states = torch.from_numpy(next_states).float()
        dones = torch.from_numpy(dones).float().reshape(-1, 1)
        return states, actions, rewards, next_states, dones

    def train(self) -> tuple[float, float]:
        s, a, r, s_prime, done_mask = self._sample_memory_buffer()

        target = r + self.gamma * self.q_target(s_prime, self.mu_target(s_prime)) * done_mask
        q_loss = func.mse_loss(self.q(s, a), target.detach())
        self.q_optimizer.zero_grad()
        q_loss.backward()
        self.q_optimizer.step()

        mu_loss = -self.q(s, self.mu(s)).mean()
        self.mu_optimizer.zero_grad()
        mu_loss.backward()
        self.mu_optimizer.step()

        self.soft_update(self.q, self.q_target)
        self.soft_update(self.mu, self.mu_target)

        return q_loss.item(), mu_loss.item()

    def soft_update(self, net, net_target):
        for param_target, param in zip(net_target.parameters(), net.parameters()):
            param_target.data.copy_(param_target.data * (1.0 - self.tau) + param.data * self.tau)