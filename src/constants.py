import numpy as np

COLLIDE_WITH_OBSTACLE_REWARD = -5.0
DIRT_R_MIN = 10.0
DIRT_R_MAX = 20.0
AGENT_R = 30.0
AGENT_MAX_SPEED = 60.0
AGENT_MAX_TURN_ANGLE = np.pi / 3.0

# ↓ Actor-Critic parameters
MU_FC1, MU_FC2 = 128, 128
Q_FC1_S, Q_FC1_A, Q_FC2 = 64, 64, 128
# ↑ Actor-Critic parameters

# ↓ Train parameters
ENV_MAX_STEPS = 300
ENV_IS_STATIC = True

# WARM_UP = False
# WARM_UP_RESTARTS = 50
# WARM_UP_MAX_STEPS = 5
#
# DISCOVER = False
# DISCOVER_MAX_STEPS = 1000

FRAMES_TO_SKIP = 3

LR_MU = 0.0001
LR_Q = 0.001
GAMMA = 0.9
BUFFER_LIMIT = 50000
BATCH_SIZE = 250
TAU = 0.01  # for target network soft update
# ↑ Train parameters