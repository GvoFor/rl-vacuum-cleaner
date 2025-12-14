import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Beta
import os

from src.states import Action
from utils import ReplayBuffer
from states import State

class MuNet(nn.Module):
    def __init__(self, fc1: int, fc2: int):
        super(MuNet, self).__init__()
        self.fc1 = nn.Linear(State.space_size(), fc1)
        self.fc2 = nn.Linear(fc1, fc2)
        self.fc_mu = nn.Linear(fc2, Action.space_size() * 2)

    # def forward(self, x: torch.Tensor):
    #     is_batch = len(x.shape) > 1
    #     x = F.relu(self.fc1(x))
    #     x = F.relu(self.fc2(x))
    #     x = F.relu(self.fc_mu(x)) + 0.0001
    #     if not is_batch: x = x.unsqueeze(0)
    #     mu = Beta(x[:,0], x[:,1]).sample()
    #     return mu.reshape(-1, ACTIONS_N) if is_batch else mu

    def forward(self, x: torch.Tensor):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        mu = F.sigmoid(self.fc_mu(x))
        return mu


class QNet(nn.Module):
    def __init__(self, fc_s: int, fc_a: int, fc_q: int):
        super(QNet, self).__init__()
        self.fc_s = nn.Linear(State.space_size(), fc_s)
        self.fc_a = nn.Linear(Action.space_size() * 2, fc_a)
        self.fc_q = nn.Linear(fc_s + fc_a, fc_q)
        self.fc_out = nn.Linear(fc_q, 1)

    def forward(self, x: torch.Tensor, a: torch.Tensor):
        h1 = F.relu(self.fc_s(x))
        h2 = F.relu(self.fc_a(a))
        cat = torch.cat([h1, h2], dim=1)
        q = F.relu(self.fc_q(cat))
        q = self.fc_out(q)
        return q

class Agent:
    def __init__(self, lr_mu: float, lr_q: float, gamma: float, tau: float, buffer_limit: int, batch_size: int):
        self.memory = ReplayBuffer(buffer_limit, State.space_size(), Action.space_size() * 2)

        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size

        mu_fc1, mu_fc2 = 64, 128
        q_fc_s, q_fc_a, q_fc_q = 64, 64, 128
        self.q, self.q_target = QNet(q_fc_s, q_fc_a, q_fc_q), QNet(q_fc_s, q_fc_a, q_fc_q)
        self.q_target.load_state_dict(self.q.state_dict())
        self.mu, self.mu_target = MuNet(mu_fc1, mu_fc2), MuNet(mu_fc1, mu_fc2)
        self.mu_target.load_state_dict(self.mu.state_dict())

        self.lr_mu = lr_mu
        self.lr_q = lr_q
        self.mu_optimizer = optim.Adam(self.mu.parameters(), lr=lr_mu)
        self.q_optimizer = optim.Adam(self.q.parameters(), lr=lr_q)

    def remember(self, state: State, action: np.ndarray, reward: float, next_state: State, done: bool):
        state = state.as_observation_array()
        next_state = next_state.as_observation_array()
        self.memory.store_transition(state, action, reward, next_state, done)

    @staticmethod
    def _construct_action(raw_action: torch.Tensor) -> Action:
        a = 1.0 + 999.0 * raw_action # so alpha and beta of Beta distribution are in [1,1000]
        a1: float = Beta(a[0], a[1]).sample().numpy()
        a2: float = Beta(a[2], a[3]).sample().numpy()
        move_by = 2 * (a1 - 0.5)
        turn_by = 2 * (a2 - 0.5)
        return Action(move_by, turn_by)

    def choose_action(self, state: State) -> tuple[np.ndarray, Action]:
        s = torch.from_numpy(state.as_observation_array()).float()
        raw_a = self.mu(s).detach()
        return raw_a.numpy(), Agent._construct_action(raw_a)

    def reset(self):
        # self.noise.reset()
        pass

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

    def train(self):
        s, a, r, s_prime, done_mask = self._sample_memory_buffer()

        target = r + self.gamma * self.q_target(s_prime, self.mu_target(s_prime)) * done_mask
        q_loss = F.smooth_l1_loss(self.q(s, a), target.detach())
        self.q_optimizer.zero_grad()
        q_loss.backward()
        self.q_optimizer.step()

        mu_loss = -self.q(s, self.mu(s)).mean()
        self.mu_optimizer.zero_grad()
        mu_loss.backward()
        self.mu_optimizer.step()

        self._soft_update(self.q, self.q_target)
        self._soft_update(self.mu, self.mu_target)

        # print([p.grad for p in self.mu.parameters()][-1], [p.grad for p in self.q.parameters()][-1])
        # print([p.data for p in self.mu_target.parameters()][-1], [p.data for p in self.q_target.parameters()][-1])

    def _soft_update(self, net, net_target):
        for param_target, param in zip(net_target.parameters(), net.parameters()):
            param_target.data.copy_(param_target.data * (1.0 - self.tau) + param.data * self.tau)
            # param.data.copy_(param_target)