import numpy as np
import matplotlib.pyplot as plt

class OrnsteinUhlenbeckNoise:
    def __init__(self, size: int, sigma: float, theta: float, dt: float):
        self.sigma = sigma
        self.theta = theta
        self.dt = dt
        self.size = size
        self.x_prev = np.zeros(size)

    def reset(self):
        self.x_prev = np.zeros_like(self.size)

    def __call__(self):
        x = self.x_prev - self.theta * self.dt * self.x_prev + \
            self.sigma * np.sqrt(2 * self.dt * self.theta) * np.random.normal(size=self.size)

        self.x_prev = x

        return x

noise = OrnsteinUhlenbeckNoise(1, 1.0, 0.01, 0.01)

T = 200
t = np.arange(0, T + noise.dt / 2, noise.dt)
v = np.zeros_like(t, dtype=np.ndarray)
v[0] = np.array([0.9])
for i in range(1, len(t)):
    x = noise() + v[0]
    x = np.clip(x, -1.0, 1.0)
    noise.x_prev = x - v[0]
    noise.sigma = max(0.1, noise.sigma * 0.999)
    v[i] = x
plt.plot(t, v)
plt.show()