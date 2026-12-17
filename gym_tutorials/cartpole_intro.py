"""Phase 1 warm-up: the agent loop in CartPole, with two policies to compare.

Setup (in a fresh virtual environment, separate from the competition's):
    python -m venv gym-env && source gym-env/bin/activate
    pip install "gymnasium[classic-control]"

Run:
    python cartpole_intro.py            # plays 20 episodes per policy, prints average length
    python cartpole_intro.py --watch    # also opens a window for one episode of each

CartPole: keep a pole balanced on a cart by pushing the cart left (0) or right (1).
Observation: [cart position, cart velocity, pole angle, pole angular velocity].
Reward: +1 for every step the pole stays up; an episode ends when it falls or
after 500 steps. So the episode length is the score.
"""
import argparse
import random
import statistics

import gymnasium as gym


def random_policy(obs):
    """Agent 1 in miniature: ignore the observation."""
    return random.choice([0, 1])


def lean_policy(obs):
    """Agent 3 in miniature: a hand-written rule. Push the cart the way the pole leans."""
    angle, angular_velocity = obs[2], obs[3]
    return 1 if angle + 0.5 * angular_velocity > 0 else 0


def play(policy, episodes, render_mode=None, seed=0):
    env = gym.make("CartPole-v1", render_mode=render_mode)
    lengths = []
    for i in range(episodes):
        obs, info = env.reset(seed=seed + i)    # start an episode: the first observation
        total = 0
        done = False
        while not done:                          # the agent loop: observe, decide, act
            action = policy(obs)                 # decide
            obs, reward, terminated, truncated, info = env.step(action)   # act, observe
            total += reward
            done = terminated or truncated       # pole fell, or 500 steps reached
        lengths.append(total)
    env.close()
    return lengths


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true", help="show one episode of each policy")
    args = parser.parse_args()

    for name, policy in [("random", random_policy), ("lean", lean_policy)]:
        if args.watch:
            play(policy, 1, render_mode="human")
        lengths = play(policy, 20)
        print(f"{name:>6}: average {statistics.mean(lengths):6.1f} steps "
              f"(min {min(lengths):.0f}, max {max(lengths):.0f}) over 20 episodes")