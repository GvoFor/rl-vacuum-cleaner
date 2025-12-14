import pygame
import numpy as np

from environment import Environment
from agent import Agent
from core import State, Action

from numpy.random import seed
from torch.random import manual_seed

from constants import WIDTH, HEIGHT, FPS, UPS, FRAMES_TO_SKIP, TEST_SCENARIO, TEST_ENV_MAX_STEPS, TEST_MODEL_PATH, \
    TEST_MODEL_ID
from utils import format_or

seed(1)
manual_seed(1)

pygame.init()

BG_COLOR = (0, 0, 0)
FG_COLOR = (255, 255, 255)
UPS_DELTA_TIME = 1.0 / UPS
FPS_DELTA_TIME = 1.0 / FPS

screen = pygame.display.set_mode((WIDTH, HEIGHT))

# pygame.display.set_caption("Vacuum Cleaner")
pygame.display.set_caption(f'{TEST_MODEL_PATH}/{TEST_MODEL_ID}')
font = pygame.sysfont.SysFont('Arial', 18)
tiny_font = pygame.sysfont.SysFont('Arial', 12)

clock = pygame.time.Clock()
frames_counter = 0
updates_counter = 0
timer = 0
actual_fps = 0.0
actual_ups = 0.0

environment = Environment(screen.get_width(), screen.get_height(), scenario=TEST_SCENARIO, max_steps=TEST_ENV_MAX_STEPS)
agent = Agent(environment.get_states_n(), environment.get_actions_n(), noise_sigma=None)
agent.load(TEST_MODEL_PATH, TEST_MODEL_ID)


episode_score = 0.0
last_episode_score = None
best_score = None
predicted_q = None
last_predicted_q = None
state, state_np = environment.reset()

def step() -> tuple[State, np.ndarray, Action]:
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
show_details = False
delta = 0.0
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_i:
                show_details = not show_details

    screen.fill(BG_COLOR)

    last_action = None
    while delta >= UPS_DELTA_TIME:
        state, state_np, last_action = step()
        updates_counter += 1
        delta -= UPS_DELTA_TIME

    if state.obstacle is not None:
        o_x, o_y, o_r = map(int, state.obstacle.as_tuple())
        pygame.draw.circle(screen, (120, 120, 120), (o_x, o_y), o_r)

    if state.moving_obstacle is not None:
        o_x, o_y, o_r, o_theta, _, o_speed = state.moving_obstacle.as_tuple()
        dx, dy = np.array([-np.sin(o_theta), np.cos(o_theta)]) * np.sign(o_speed)
        o_x1, o_y1 = o_x + o_r * dx, o_y + o_r * dy
        o_x, o_y, o_r, o_x1, o_y1 = map(int, (o_x, o_y, o_r, o_x1, o_y1))
        pygame.draw.circle(screen, (120, 120, 120), (o_x, o_y), o_r)
        pygame.draw.line(screen, (200, 200, 200), (o_x, o_y), (o_x1, o_y1), 2)

    d_x, d_y, d_r = map(int, state.dirt.as_tuple())
    pygame.draw.circle(screen, (20, 20, 120), (d_x, d_y), d_r)

    a_x, a_y, a_theta, a_r, _, _ =state.agent.as_tuple()
    a_x1, a_y1 = a_x + a_r * np.cos(a_theta), a_y + a_r * np.sin(a_theta)
    a_x, a_y, a_r, a_x1, a_y1 =  map(int, (a_x, a_y, a_r, a_x1, a_y1))
    pygame.draw.circle(screen, (120, 20, 20), (a_x, a_y), a_r)
    pygame.draw.line(screen, (200, 200, 200), (a_x, a_y), (a_x1, a_y1), 2)

    text_to_render = [
        f'episode #{environment.episode_counter} | step #{environment.step_counter}, score: {episode_score:.2f}, Q: {format_or(predicted_q)}',
        f'last action: {format_or(last_action)}',
        f'last episode | score: {format_or(last_episode_score)}, best: {format_or(best_score)}, Q: {format_or(last_predicted_q)}',
    ] if show_details else [
        f'Press \'i\' to show/hide details',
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