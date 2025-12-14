import pygame
from numpy import cos, sin, ndarray

from environment import Environment
from agent import Agent
from core import State, Action

from numpy.random import seed
from torch.random import manual_seed

from constants import WIDTH, HEIGHT, FPS, UPS, FRAMES_TO_SKIP, GAMMA
from utils import format_or

seed(1)
manual_seed(1)

pygame.init()

BG_COLOR = (0, 0, 0)
FG_COLOR = (255, 255, 255)
UPS_DELTA_TIME = 1.0 / UPS
FPS_DELTA_TIME = 1.0 / FPS

screen = pygame.display.set_mode((WIDTH, HEIGHT))

pygame.display.set_caption("Vacuum Cleaner")
font = pygame.sysfont.SysFont('Arial', 18)
tiny_font = pygame.sysfont.SysFont('Arial', 12)

clock = pygame.time.Clock()
frames_counter = 0
updates_counter = 0
timer = 0
actual_fps = 0.0
actual_ups = 0.0

environment = Environment(screen.get_width(), screen.get_height(), max_steps=500)
agent = Agent(noise_sigma=None)
agent.load('runs/experiment_20251213-210455/models', 400)


episode_score = 0.0
last_episode_score = None
best_score = None
predicted_q = None
last_predicted_q = None
state, state_np = environment.reset()

def step() -> tuple[State, ndarray, Action]:
    global predicted_q, last_predicted_q, episode_score, best_score, last_episode_score

    action_np = agent.choose_action(state_np)
    action = Action.from_numpy(action_np)
    next_state, next_state_np, reward, done, truncated = environment.step(action, UPS_DELTA_TIME, FRAMES_TO_SKIP)

    episode_score += reward

    if predicted_q is None:
        predicted_q = agent.evaluate_q(state_np, action_np)

    if done or truncated:
        if best_score is None or episode_score > best_score:
            best_score = episode_score
        last_episode_score = episode_score
        episode_score = 0.0
        next_state, next_state_np = environment.reset()
        last_predicted_q = predicted_q
        predicted_q = None

    return next_state, next_state_np, action

running = True
delta = 0.0
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    screen.fill(BG_COLOR)

    last_action = None
    while delta >= UPS_DELTA_TIME:
        state, state_np, last_action = step()
        updates_counter += 1
        delta -= UPS_DELTA_TIME

    ax, ay, theta, ar, _, _ = state.agent.as_tuple()
    dx, dy, dr = state.dirt.as_tuple()
    pygame.draw.circle(screen, (20, 20, 120), (int(dx), int(dy)), int(dr))
    ax1, ay1 = ax + ar * cos(theta), ay + ar * sin(theta)
    pygame.draw.circle(screen, (120, 20, 20), (int(ax), int(ay)), int(ar))
    pygame.draw.line(screen, (200, 200, 200), (int(ax), int(ay)), (int(ax1), int(ay1)), 2)

    text_to_render = [
        f'episode #{environment.episode_counter} | step #{environment.step_counter}, score: {episode_score:.2f}, Q: {format_or(predicted_q)}',
        f'last action: {format_or(last_action)}',
        f'last episode | score: {format_or(last_episode_score)}, best: {format_or(best_score)}, Q: {format_or(last_predicted_q)}',
    ]

    for i, text in enumerate(text_to_render):
        screen.blit(
            font.render(text, True, FG_COLOR),
            (10, 10 + 28 * i),
        )

    text_to_render = [
        f'fps: {actual_fps:.2f}',
        f'ups: {actual_ups:.2f}',
    ]
    for i, text in enumerate(text_to_render):
        screen.blit(
            font.render(text, True, FG_COLOR),
            (screen.get_width() - 100, 10 + 28 * i),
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