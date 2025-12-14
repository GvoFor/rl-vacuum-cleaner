import pygame
import torch
from numpy import cos, sin, ndarray

from collections import deque
from environment import Environment
from agent import Agent
from core import State, Action

from numpy.random import seed
from torch.random import manual_seed

from constants import MU_FC1, MU_FC2, Q_FC1_A, Q_FC1_S, Q_FC2, \
    ENV_IS_STATIC, ENV_MAX_STEPS, FRAMES_TO_SKIP, BUFFER_LIMIT, \
    LR_MU, LR_Q, GAMMA, TAU, BATCH_SIZE

seed(1)
manual_seed(1)


pygame.init()

BG_COLOR = (0, 0, 0)
FG_COLOR = (255, 255, 255)

WIDTH, HEIGHT = 800, 600
screen = pygame.display.set_mode((WIDTH, HEIGHT))

pygame.display.set_caption("Temp")
font = pygame.sysfont.SysFont('Arial', 18)
tiny_font = pygame.sysfont.SysFont('Arial', 12)

UPS = 60
FPS = 20
UPS_DELTA_TIME = 1.0 / UPS
FPS_DELTA_TIME = 1.0 / FPS
clock = pygame.time.Clock()
frames_counter = 0
updates_counter = 0
timer = 0
actual_fps = 0.0
actual_ups = 0.0

environment = Environment(screen.get_rect(), static=ENV_IS_STATIC, max_steps=ENV_MAX_STEPS)
agent = Agent(lr_mu=LR_MU, lr_q=LR_Q, gamma=GAMMA, tau=TAU, buffer_limit=BUFFER_LIMIT, batch_size=BATCH_SIZE)
# agent.load()

state, state_np = environment.reset()

predicted_q = agent.q(torch.from_numpy(state_np).float().unsqueeze(0), agent.mu_target(torch.from_numpy(state_np).float().unsqueeze(0))).detach().numpy()[0,0]
episode_score = 0.0
best_score = None
avg_score = None
best_avg_score = None
last_n_episodes_scores = deque(maxlen=10)

# if WARM_UP:
#     print("WARMING UP")
#     for i in range(WARM_UP_RESTARTS):
#         done = False
#         while not done or environment.step_counter < WARM_UP_MAX_STEPS:
#             raw_action, action = agent.choose_action(state)
#             new_state, reward, done = environment.step(state, action, UPS_DELTA_TIME)
#             agent.remember(state, raw_action, reward * 0.1, new_state, done)
#         state = environment.reset()
#         print(f'[WARMING UP] {i} is done')

# if DISCOVER:
#     counter = 0
#     while counter < DISCOVER_MAX_STEPS:
#         done = False
#         while not done and counter < DISCOVER_MAX_STEPS:
#             action_np = agent.choose_action(state_np)
#             action = Action.from_numpy(action_np)
#             next_state, next_state_np, reward, done = environment.step(action, UPS_DELTA_TIME)
#             agent.remember(state_np, action_np, reward, next_state_np, done)
#             counter += 1
#         state, state_np = environment.reset()

def step() -> tuple[State, ndarray]:
    global predicted_q, episode_score, best_score, last_n_episodes_scores, avg_score, best_avg_score

    action_np = agent.choose_action(state_np)
    action = Action.from_numpy(action_np)
    next_state, next_state_np, reward, done, truncated = environment.step(action, UPS_DELTA_TIME, FRAMES_TO_SKIP)
    agent.remember(state_np, action_np, reward, next_state_np, done)

    episode_score += reward

    if environment.step_counter % (BATCH_SIZE // 10) == 0 and environment.step_counter != 0:
        agent.train()


    text_to_render = [
        f'episode #{environment.episode_counter}, step #{environment.step_counter}, score: {episode_score:.2f}, predicted Q: {predicted_q:.2f}',
        f'last episode score: {'--' if len(last_n_episodes_scores) == 0 else f'{last_n_episodes_scores[-1]:.2f}'}, best: {'--' if best_score is None else f'{best_score:.2f}'}',
        f'last {last_n_episodes_scores.maxlen} episodes avg. score: {'--' if avg_score is None else f'{avg_score:.2f}'}, best: {'--' if best_avg_score is None else f'{best_avg_score:.2f}'}',
        f'Noise.sigma: {agent.noise.sigma:.4f}, {action:.2f}',
    ]

    for i, text in enumerate(text_to_render):
        screen.blit(
            font.render(text, True, FG_COLOR, BG_COLOR),
            (10, 10 + 28 * i),
        )

    if done or truncated:
        last_n_episodes_scores.append(episode_score)
        if best_score is None or episode_score > best_score:
            best_score = episode_score
        episode_score = 0.0
        avg_score = sum(last_n_episodes_scores) / len(last_n_episodes_scores)
        if best_avg_score is None or avg_score > best_avg_score:
            best_avg_score = avg_score
        agent.reset()
        next_state, next_state_np = environment.reset()
        predicted_q = agent.q(torch.from_numpy(next_state_np).float().unsqueeze(0), agent.mu_target(torch.from_numpy(next_state_np).float().unsqueeze(0))).detach().numpy()[0,0]

    return next_state, next_state_np

running = True
pause = False
delta = 0.0
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_s:
                agent.save()
            elif event.key == pygame.K_l:
                agent.load()

    if not pause:
        screen.fill(BG_COLOR)

        while delta >= UPS_DELTA_TIME:
            state, state_np = step()
            updates_counter += 1
            delta -= UPS_DELTA_TIME

        ax, ay, theta, ar, _, _ = state.agent.as_tuple()
        dx, dy, dr = state.dirt.as_tuple()
        pygame.draw.circle(screen, (20, 20, 120), (int(dx), int(dy)), int(dr))
        ax1, ay1 = ax + ar * cos(theta), ay + ar * sin(theta)
        pygame.draw.circle(screen, (120, 20, 20), (int(ax), int(ay)), int(ar))
        pygame.draw.line(screen, (200, 200, 200), (int(ax), int(ay)), (int(ax1), int(ay1)), 2)

        text_to_render = [
            f'fps: {actual_fps:.2f}',
            f'ups: {actual_ups:.2f}',
        ]
        for i, text in enumerate(text_to_render):
            screen.blit(
                font.render(text, True, FG_COLOR, BG_COLOR),
                (screen.get_width() - 100, 10 + 28 * i),
            )

        text_to_render = [
            f'lr_mu: {LR_MU} | lr_q: {LR_Q} | tau: {TAU} | gamma: {GAMMA} | batch_size: {BATCH_SIZE}',
            f'mu_fc1: {MU_FC1} | mu_fc2: {MU_FC2} | q_fc1_a: {Q_FC1_A} | q_fc1_s: {Q_FC1_S} | q_fc2: {Q_FC2}',
            f'env_max_steps: {ENV_MAX_STEPS} | skip_frames: {FRAMES_TO_SKIP} | buffer_limit: {BUFFER_LIMIT}',
        ]
        for i, text in enumerate(text_to_render):
            screen.blit(
                font.render(text, True, FG_COLOR, BG_COLOR),
                (10, screen.get_height() - (24 + 18 * i)),
            )

        pygame.display.flip()

        delta += FPS_DELTA_TIME
        frames_counter += 1

    timer += clock.tick(FPS)

    if timer >= 1000:
        actual_fps = 1000.0 * frames_counter / timer
        actual_ups = 1000.0 * updates_counter / timer
        frames_counter = 0
        updates_counter = 0
        timer = 0

pygame.quit()