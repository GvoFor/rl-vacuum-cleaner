from torch.utils.tensorboard import SummaryWriter
import os
from datetime import datetime

from environment import Environment
from agent import Agent
from core import Action

from numpy.random import seed
from torch.random import manual_seed

seed(1)
manual_seed(1)


from constants import WIDTH, HEIGHT, UPS_DELTA_TIME, ENV_SCENARIO, ENV_MAX_STEPS, FRAMES_TO_SKIP, \
    TRAIN_EVERY__STEP, TRAIN_MAX_EPISODES, SAVE_MODELS_EVERY__EPISODE, PRETRAINED_MODEL_ID, PRETRAINED_MODEL_PATH

log_dir = os.path.join("runs", "experiment_" + datetime.now().strftime("%Y%m%d-%H%M%S"))
models_dir = os.path.join(log_dir, 'models')
writer = SummaryWriter(log_dir=log_dir)

environment = Environment(WIDTH, HEIGHT, scenario=ENV_SCENARIO, max_steps=ENV_MAX_STEPS)
agent = Agent(states_n=environment.get_states_n(), actions_n=environment.get_actions_n())
if PRETRAINED_MODEL_PATH is not None:
    agent.load(PRETRAINED_MODEL_PATH, PRETRAINED_MODEL_ID)

episode = 0
global_step = 0

for episode in range(1, TRAIN_MAX_EPISODES + 1):
    state, state_np = environment.reset()
    episode_reward = 0
    step_count = 0
    done = False
    truncated = False
    q_values = []
    actor_losses = []
    critic_losses = []

    while not (done or truncated):
        action_np = agent.choose_action(state_np)
        action = Action.from_numpy(action_np)
        next_state, next_state_np, reward, done, truncated = environment.step(action, UPS_DELTA_TIME, FRAMES_TO_SKIP)
        agent.remember(state_np, action_np, reward, next_state_np, done)

        if len(q_values) == 0:
            q_values.append(agent.evaluate_q(state_np, action_np))

        if step_count % TRAIN_EVERY__STEP == 0 and step_count > 0:
            q_value = agent.evaluate_q(state_np, action_np)
            q_values.append(q_value)

            critic_loss, actor_loss = agent.train()
            actor_losses.append(actor_loss)
            critic_losses.append(critic_loss)
            writer.add_scalar('step/critic_loss', critic_loss, global_step)
            writer.add_scalar('step/actor_loss', actor_loss, global_step)
            writer.add_scalar('step/q_value', q_value, global_step)

        state = next_state
        state_np = next_state_np
        episode_reward += reward
        step_count += 1
        global_step += 1

    print(f"Episode #{episode}: steps={step_count}, accumulated_reward={episode_reward:.2f}")
    writer.add_scalar('episode/reward', episode_reward, episode)
    writer.add_scalar('episode/steps', step_count, episode)
    if agent.noise.sigma > 0:
        writer.add_scalar('episode/noise_sigma', agent.noise.sigma, episode)

    writer.add_scalar('episode/q_value_0', q_values[0], episode)
    if len(critic_losses) > 0:
        writer.add_scalar('episode/q_value', sum(q_values[1:]) / (len(q_values) - 1), episode)
        writer.add_scalar('episode/critic_loss', sum(critic_losses) / len(critic_losses), episode)
        writer.add_scalar('episode/actor_loss', sum(actor_losses) / len(actor_losses), episode)

    # writer.flush()

    if episode % SAVE_MODELS_EVERY__EPISODE == 0:
        agent.save(models_dir, episode)

    agent.decay_noise()

writer.close()