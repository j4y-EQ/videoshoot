#!/usr/bin/env python3
"""
play.py  -  Watch a trained BipedalWalker-v3 agent run.

Usage:
  python play.py                                         # use best_model/walker_best.zip
  python play.py --model checkpoints/walker_0050000.zip  # use specific checkpoint
  python play.py --episodes 5                            # stop after 5 episodes
"""
import sys
import io
import time
import argparse
from pathlib import Path

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import warnings
import os
warnings.filterwarnings("ignore")
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

import gymnasium as gym
from stable_baselines3 import SAC

BEST_MODEL_PATH = Path("best_model") / "walker_best"
FPS = 50


def main():
    parser = argparse.ArgumentParser(description="Watch a trained BipedalWalker-v3 agent.")
    parser.add_argument(
        "--model", default=str(BEST_MODEL_PATH),
        help="Path to model .zip (default: best_model/walker_best)",
    )
    parser.add_argument(
        "--episodes", type=int, default=0,
        help="Number of episodes to run (default: 0 = run forever)",
    )
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.with_suffix(".zip").exists() and not model_path.exists():
        print(f"\n  Model not found: {model_path}")
        print("  Train first with:  python train2.py\n")
        sys.exit(1)

    print(f"\n  Loading model: {model_path}")
    model = SAC.load(str(model_path), device="auto")

    env = gym.make("BipedalWalker-v3", render_mode="human")
    print(f"  Running {'forever' if args.episodes == 0 else f'{args.episodes} episode(s)'}."
          "  Press Ctrl+C to quit.\n")

    episode = 0
    try:
        while args.episodes == 0 or episode < args.episodes:
            obs, _ = env.reset()
            done = False
            total = 0.0
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                total += float(reward)
                time.sleep(1.0 / FPS)
            episode += 1
            print(f"  Episode {episode:>3}  reward: {total:+.1f}")
    except KeyboardInterrupt:
        print("\n  Stopped.")
    finally:
        env.close()


if __name__ == "__main__":
    main()
