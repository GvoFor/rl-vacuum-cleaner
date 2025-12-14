import numpy as np

# ↓ Pygame
WIDTH, HEIGHT = 600, 600
UPS = 60
FPS = 20
# ↑ Pygame

DIRT_R = 10.0
AGENT_R = 30.0
AGENT_MAX_SPEED = 60.0
AGENT_MAX_TURN_ANGLE = np.pi / 3.0

# ↓ Actor-Critic parameters
MU_FC1, MU_FC2 = 256, 256
Q_FC1_S, Q_FC1_A, Q_FC2 = 128, 128, 256
NOISE_SIGMA = 0.05
NOISE_DECAY_RATE = 0.95
# ↑ Actor-Critic parameters

# ↓ Train parameters
ENV_MAX_STEPS = 500
ENV_IS_STATIC = False

FRAMES_TO_SKIP = 3

LR_MU = 0.0001
LR_Q = 0.001
GAMMA = 0.99
BUFFER_LIMIT = 50000
BATCH_SIZE = 500
TAU = 0.005
# ↑ Train parameters