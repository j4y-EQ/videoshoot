#!/usr/bin/env python3
"""
train.py  -  BipedalWalker-v3  |  SAC  |  Rich Terminal Dashboard
Visual AI training script optimized for screen recording.
"""
import sys
import io

# Must be first: force UTF-8 so sparkline block chars render on Windows
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import os
import time
import copy
import queue
import threading
import warnings
from collections import deque
from pathlib import Path

# Suppress noisy pygame/gymnasium warnings
warnings.filterwarnings("ignore")
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

# ── Dependency check ──────────────────────────────────────────────────────────
def _check_deps():
    missing = []
    for pkg in ["gymnasium", "stable_baselines3", "torch", "numpy"]:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"\n  Missing packages: {', '.join(missing)}")
        print("  Run:\n    python -m pip install swig 'gymnasium[box2d]' torch stable-baselines3\n")
        sys.exit(1)

_check_deps()

import numpy as np
import pygame
import torch
import gymnasium as gym
from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback

from rich.console import Console
from rich.layout import Layout
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.live import Live
from rich.align import Align
from rich.rule import Rule
from rich.status import Status
from rich import box as rbox

# ── Config ────────────────────────────────────────────────────────────────────
TOTAL_TIMESTEPS  = 500_000
EVAL_FPS         = 50       # Playback speed of the async render window (frames/sec)
WEIGHT_SYNC_FREQ = 200      # Push policy weights to render thread every N steps
CHECKPOINT_FREQ  = 50_000   # Save .zip every N steps
DASHBOARD_FREQ   = 50       # Refresh terminal every N steps

# SAC hyperparameters (tuned for BipedalWalker-v3 via RL Baselines3 Zoo)
LR              = 7.3e-4
BUFFER_SIZE     = 300_000
LEARNING_STARTS = 10_000    # Collect diverse experience before first gradient update
BATCH_SIZE      = 256
TAU             = 0.02      # Fast target network updates
GAMMA           = 0.98
TRAIN_FREQ      = 64        # Collect 64 steps, then do 64 gradient updates
GRADIENT_STEPS  = 64        # 1 gradient update per env step (rl-baselines3-zoo tuned)

CHECKPOINT_DIR  = Path("checkpoints")
BEST_MODEL_DIR  = Path("best_model")
BEST_MODEL_PATH = BEST_MODEL_DIR / "walker_best"

SPARK_CHARS     = "▁▂▃▄▅▆▇█"
HISTORY_LEN     = 200
EVAL_HIST_LEN   = 50

PHASES = [
    (-999,  -50, "FALLING",   "bold red"),
    ( -50,   50, "STUMBLING", "bold yellow"),
    (  50,  200, "WALKING",   "bold green"),
    ( 200,  999, "RUNNING",   "bold bright_green"),
]

# ── Visual helpers ────────────────────────────────────────────────────────────
def sparkline(values, width: int = 40) -> str:
    vals = list(values)[-width:]
    if not vals:
        return SPARK_CHARS[0] * width
    lo, hi = min(vals), max(vals)
    rng = hi - lo if hi != lo else 1.0
    return "".join(SPARK_CHARS[min(7, int((v - lo) / rng * 7))] for v in vals)


def reward_color(r: float) -> str:
    if r < -50:  return "red"
    if r < 50:   return "dark_orange"
    if r < 150:  return "yellow"
    if r < 250:  return "green"
    return "bright_green"


def phase_label(r: float) -> tuple[str, str]:
    for lo, hi, label, style in PHASES:
        if lo <= r < hi:
            return label, style
    return "RUNNING", "bold bright_green"


# ── ASCII Banner ──────────────────────────────────────────────────────────────
BANNER = r"""
     ___    ____   _______ ____  ___    _____   ___   _______   ___   _______
    /   |  /  _/  /_  __// __ \/   |  /  _/ | / /  / ____/ /  / | | / / ____/
   / /| |  / /     / /  / /_/ / /| |  / / | |/ /  / / __/ /  /  | |/ / / __
  / ___ |_/ /     / /  / _, _/ ___ |_/ / /   /  / /_/ / /__/ /|  /  / /_/ /
 /_/  |_/___/    /_/  /_/ |_/_/  |_/___//_/|_/   \____/____/_/ |_/  \____/
"""

def print_banner(console: Console):
    console.print(
        Panel(
            Align(Text(BANNER, style="bold cyan"), align="center"),
            subtitle="[dim]BipedalWalker-v3  ·  SAC Algorithm  ·  stable-baselines3[/]",
            border_style="bright_blue",
            box=rbox.DOUBLE_EDGE,
            padding=(0, 2),
        )
    )


# ── Async render thread ───────────────────────────────────────────────────────
class AsyncRenderThread(threading.Thread):
    """Continuously renders eval episodes in a background thread.

    Training pushes a copy of the policy weights into weight_queue every
    WEIGHT_SYNC_FREQ steps.  The thread loads the latest weights into its own
    local policy copy (no shared mutable state → no locks needed during
    inference) and renders continuously at EVAL_FPS.  Completed episode rewards
    are pushed into result_queue for the callback to drain into eval_history.
    """

    def __init__(self, eval_env, policy_template):
        super().__init__(daemon=True)
        self.eval_env     = eval_env
        self.weight_queue = queue.Queue(maxsize=1)
        self.result_queue = queue.Queue()
        self._stop        = threading.Event()
        self._policy      = policy_template  # independent instance passed in — no deepcopy needed

    def update_weights(self, state_dict):
        """Called from the training thread; non-blocking — skip if full."""
        cloned = {k: v.cpu().clone() for k, v in state_dict.items()}
        try:
            self.weight_queue.put_nowait(cloned)
        except queue.Full:
            pass  # render thread hasn't consumed yet; keep training

    def stop(self):
        self._stop.set()

    def run(self):
        frame_delay = 1.0 / EVAL_FPS
        obs, _ = self.eval_env.reset()
        done, ep_reward = False, 0.0

        while not self._stop.is_set():
            # Load latest weights if available
            try:
                self._policy.load_state_dict(self.weight_queue.get_nowait())
            except queue.Empty:
                pass

            if done:
                self.result_queue.put(ep_reward)
                obs, _ = self.eval_env.reset()
                done, ep_reward = False, 0.0

            t0 = time.perf_counter()
            with torch.no_grad():
                action, _ = self._policy.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = self.eval_env.step(action)
            done = terminated or truncated
            ep_reward += float(reward)

            if pygame.get_init():
                pygame.event.pump()
            wait = frame_delay - (time.perf_counter() - t0)
            if wait > 0:
                time.sleep(wait)


# ── Dashboard ─────────────────────────────────────────────────────────────────
def build_dashboard(
    stats: dict,
    ep_rewards: deque,
    eval_history: deque,
    total_steps: int,
) -> Layout:
    pct         = min(100.0, total_steps / TOTAL_TIMESTEPS * 100)
    cr          = stats.get("current_ep_reward", -300.0)
    best        = stats.get("best_reward", -999.0)
    n_ep        = stats.get("n_episodes", 0)
    n_updates   = stats.get("n_updates", 0)
    buf_fill    = stats.get("buffer_fill", 0.0)
    ent_coef    = stats.get("ent_coef")
    mean_ep_len = stats.get("mean_ep_len")
    sps         = stats.get("sps", 0.0)

    layout = Layout()
    layout.split_column(
        Layout(name="header",  size=12),
        Layout(name="main",    ratio=1),
        Layout(name="footer",  size=4),
    )
    layout["main"].split_row(
        Layout(name="stats", ratio=2),
        Layout(name="chart", ratio=3),
    )

    # Header
    phase_name, phase_style = phase_label(cr)
    BAR_WIDTH  = 64
    bar_filled = int(pct / 100 * BAR_WIDTH)
    bar_row    = "█" * bar_filled + "░" * (BAR_WIDTH - bar_filled)

    header_body = Text(justify="center")
    header_body.append("\n")
    header_body.append("AI  TRAINING", style="bold bright_cyan")
    header_body.append("     |     ", style="dim")
    header_body.append("BipedalWalker-v3", style="bold white")
    header_body.append("     |     ", style="dim")
    header_body.append("SAC  Algorithm", style="bold magenta")
    header_body.append("\n\n")
    # Three-line thick progress bar
    for _ in range(3):
        header_body.append(f"  {bar_row}\n", style="bold yellow")
    header_body.append(
        f"\n  {pct:.1f}%   ·   {total_steps:,} / {TOTAL_TIMESTEPS:,} steps   ·   ",
        style="bold white",
    )
    header_body.append(f"{phase_name}", style=phase_style)

    layout["header"].update(Panel(header_body, border_style="bright_blue", box=rbox.DOUBLE_EDGE))

    # Stats table
    st = Table(box=rbox.ROUNDED, expand=True, show_header=False, padding=(1, 4))
    st.add_column("k", style="bold bright_cyan", no_wrap=True, width=22)
    st.add_column("v", justify="right", no_wrap=True)

    st.add_row("Training Steps",  f"[bold white]{total_steps:,}[/]  [dim]/ {TOTAL_TIMESTEPS:,}[/]")
    st.add_row("Episodes",        f"[bold white]{n_ep:,}[/]")
    st.add_section()

    cr_t = Text(f"{cr:+.1f}", style=f"bold {reward_color(cr)}")
    st.add_row("Episode Reward",  cr_t)
    best_style = "bold bright_green" if best > 200 else "bold white"
    st.add_row("Best Reward",     Text(f"{best:+.1f}", style=best_style))

    rlist = list(ep_rewards)
    if rlist:
        last10 = rlist[-10:]
        mean10 = sum(last10) / len(last10)
        st.add_row("Mean  (10 ep)", Text(f"{mean10:+.1f}", style=f"bold {reward_color(mean10)}"))
    st.add_section()

    if sps > 0:
        st.add_row("Steps / sec", Text(f"{sps:.0f}", style="bold white"))

    layout["stats"].update(
        Panel(st, title="[bold cyan]STATISTICS[/]", border_style="cyan", box=rbox.ROUNDED)
    )

    # Chart
    chart = Text()
    chart.append("Training Rewards  (last 60 episodes)\n\n", style="bold white")

    ep_list = list(ep_rewards)
    if ep_list:
        chart.append(sparkline(ep_list, 60) + "\n\n", style="green")
        recent = ep_list[-60:]
        chart.append("  min ", style="dim")
        chart.append(f"{min(recent):+.0f}", style="bold red")
        chart.append("     max ", style="dim")
        chart.append(f"{max(recent):+.0f}", style="bold bright_green")
        if len(recent) > 4:
            half  = len(recent) // 2
            trend = (sum(recent[half:]) / len(recent[half:])
                   - sum(recent[:half])  / len(recent[:half]))
            chart.append("     trend ", style="dim")
            arrow = f"+{trend:.0f}" if trend >= 0 else f"{trend:.0f}"
            chart.append(f"{'↑' if trend >= 0 else '↓'} {arrow}",
                         style="bold bright_green" if trend >= 0 else "bold red")
    else:
        chart.append(SPARK_CHARS[0] * 60 + "\n\n", style="dim red")
        if total_steps < LEARNING_STARTS:
            chart.append(f"  Filling replay buffer...  {total_steps:,} / {LEARNING_STARTS:,} steps\n", style="bold yellow")
            chart.append("  Learning begins at step 10,000", style="dim yellow")
        else:
            chart.append("  Collecting first episodes...", style="dim italic")

    if eval_history:
        chart.append("\n\n\n")
        chart.append("Eval History  (render window)\n\n", style="bold white")
        chart.append(sparkline(eval_history, 60), style="bold cyan")
        ev_list = list(eval_history)
        chart.append(f"     latest ", style="dim")
        chart.append(f"{ev_list[-1]:+.1f}", style=f"bold {reward_color(ev_list[-1])}")

    layout["chart"].update(
        Panel(chart, title="[bold yellow]REWARD CHART[/]",
              border_style="yellow", box=rbox.ROUNDED)
    )

    # Footer
    foot = Text(justify="center")
    foot.append("\n")
    if total_steps < LEARNING_STARTS:
        foot.append("  RANDOM EXPLORATION  ", style="bold yellow")
        foot.append("  |  ", style="dim")
    foot.append("  Ctrl+C to stop  ", style="bold white")
    foot.append("  |  ", style="dim")
    foot.append(f"  Checkpoint every {CHECKPOINT_FREQ:,} steps  ", style="white")
    foot.append("  |  ", style="dim")
    foot.append(f"  Render @ {EVAL_FPS} fps  ", style="white")
    layout["footer"].update(Panel(foot, border_style="dim blue", box=rbox.ROUNDED))

    return layout


# ── Animated startup ──────────────────────────────────────────────────────────
def animated_startup(console: Console, resume_path: str | None = None):
    console.print()

    with Status("[cyan]Creating directories...[/]", console=console, spinner="dots"):
        CHECKPOINT_DIR.mkdir(exist_ok=True)
        BEST_MODEL_DIR.mkdir(exist_ok=True)
        time.sleep(0.4)
    console.print("[green]✓[/] Directories ready")

    with Status("[cyan]Initializing training environment (BipedalWalker-v3, headless)...[/]",
                console=console, spinner="arc"):
        train_env = Monitor(gym.make("BipedalWalker-v3"))
        time.sleep(0.5)
    console.print("[green]✓[/] Training environment ready  [dim](headless — maximum speed)[/]")

    with Status("[cyan]Initializing render environment (render_mode=human)...[/]",
                console=console, spinner="arc"):
        eval_env = Monitor(gym.make("BipedalWalker-v3", render_mode="human"))
        time.sleep(0.5)
    console.print("[green]✓[/] Render environment ready  [dim](pygame window appears during eval)[/]")

    with Status("[cyan]Building SAC neural network  (MlpPolicy  400 x 300)...[/]",
                console=console, spinner="bouncingBall"):
        model = SAC(
            policy="MlpPolicy",
            env=train_env,
            learning_rate=LR,
            buffer_size=BUFFER_SIZE,
            learning_starts=LEARNING_STARTS,
            batch_size=BATCH_SIZE,
            tau=TAU,
            gamma=GAMMA,
            ent_coef="auto",
            use_sde=True,
            train_freq=TRAIN_FREQ,
            gradient_steps=GRADIENT_STEPS,
            policy_kwargs=dict(net_arch=[400, 300], log_std_init=-3),
            verbose=0,
            device="auto",
        )
        time.sleep(0.6)
    console.print("[green]✓[/] SAC model initialized  [dim](actor  +  2 critics  +  auto temperature)[/]")

    if resume_path:
        with Status(f"[cyan]Loading weights from {resume_path}...[/]",
                    console=console, spinner="dots"):
            loaded = SAC.load(resume_path, env=train_env, device="auto")
            model.set_parameters(loaded.get_parameters())
            time.sleep(0.3)
        console.print(f"[green]✓[/] Resumed from [bold cyan]{resume_path}[/]")

    ready_msg = (
        "[bold green]All systems go![/]  Starting in 3 seconds...\n\n"
        + ("[dim]Continuing from saved model — policy is pre-trained.[/]"
           if resume_path else
           "[dim]The render window will appear immediately and animate continuously.\n"
           "Tip: put your terminal on the left and the render window on the right.[/]")
    )
    console.print()
    console.print(
        Panel(
            ready_msg,
            border_style="green",
            title="[bold]READY[/]",
        )
    )
    time.sleep(3.0)
    console.print()
    return train_env, eval_env, model


# ── Callback ──────────────────────────────────────────────────────────────────
class DashboardCallback(BaseCallback):
    def __init__(
        self,
        live: Live,
        render_thread: AsyncRenderThread,
        checkpoint_freq: int = CHECKPOINT_FREQ,
        dashboard_freq: int  = DASHBOARD_FREQ,
    ):
        super().__init__(verbose=0)
        self.live            = live
        self.render_thread   = render_thread
        self.checkpoint_freq = checkpoint_freq
        self.dashboard_freq  = dashboard_freq

        self.ep_rewards         = deque(maxlen=HISTORY_LEN)
        self.ep_lengths         = deque(maxlen=HISTORY_LEN)
        self.eval_history       = deque(maxlen=EVAL_HIST_LEN)
        self.n_episodes         = 0
        self.best_reward        = -float("inf")
        self.current_ep_reward  = -300.0
        self._sps_step          = 0
        self._sps_time          = time.perf_counter()
        self._sps_cache         = 0.0

    def _compute_sps(self) -> float:
        now = time.perf_counter()
        dt  = now - self._sps_time
        if dt >= 1.0:
            dn = self.num_timesteps - self._sps_step
            self._sps_cache = dn / dt
            self._sps_time  = now
            self._sps_step  = self.num_timesteps
        return self._sps_cache

    def _stats(self) -> dict:
        ep_len_list = list(self.ep_lengths)
        mean_ep_len = (sum(ep_len_list[-10:]) / len(ep_len_list[-10:])
                       if ep_len_list else None)
        return {
            "current_ep_reward": self.current_ep_reward,
            "best_reward":       self.best_reward,
            "n_episodes":        self.n_episodes,
            "mean_ep_len":       mean_ep_len,
            "n_updates":         getattr(self.model, "_n_updates", 0),
            "buffer_fill":       self.model.replay_buffer.size() / BUFFER_SIZE * 100,
            "ent_coef":          self.model.logger.name_to_value.get("train/ent_coef"),
            "sps":               self._compute_sps(),
        }

    def _on_training_start(self) -> None:
        self._refresh()

    def _refresh(self):
        self.live.update(
            build_dashboard(self._stats(), self.ep_rewards,
                            self.eval_history, self.num_timesteps)
        )

    def _on_step(self) -> bool:
        # Extract completed episode rewards via Monitor wrapper
        for done, info in zip(
            self.locals.get("dones", [False]),
            self.locals.get("infos", [{}]),
        ):
            if done:
                ep_info = info.get("episode")
                if ep_info is not None:
                    r = float(ep_info["r"])
                    self.ep_rewards.append(r)
                    self.ep_lengths.append(float(ep_info["l"]))
                    self.n_episodes += 1
                    self.current_ep_reward = r
                    if r > self.best_reward:
                        self.best_reward = r
                        self.model.save(str(BEST_MODEL_PATH))

        # Checkpoint
        if self.num_timesteps > 0 and self.num_timesteps % self.checkpoint_freq == 0:
            path = CHECKPOINT_DIR / f"walker_{self.num_timesteps:07d}"
            self.model.save(str(path))

        # Push latest weights to async render thread
        if self.num_timesteps % WEIGHT_SYNC_FREQ == 0:
            self.render_thread.update_weights(self.model.policy.state_dict())

        # Drain completed eval episode rewards from render thread
        while not self.render_thread.result_queue.empty():
            try:
                self.eval_history.append(self.render_thread.result_queue.get_nowait())
            except queue.Empty:
                break

        # Dashboard refresh
        if self.num_timesteps % self.dashboard_freq == 0:
            self._refresh()

        return True

    def _on_training_end(self) -> None:
        self._refresh()


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    console = Console(force_terminal=True)

    print_banner(console)

    # ── Resume prompt ─────────────────────────────────────────────────────────
    resume_path = None
    saved = BEST_MODEL_PATH.with_suffix(".zip")
    if saved.exists():
        console.print(
            Panel(
                f"Saved model found: [bold cyan]{saved}[/]\n\n"
                "  [bold][R][/]  Resume training from best model\n"
                "  [bold][S][/]  Start fresh (new training run)",
                title="[bold yellow]RESUME?[/]",
                border_style="yellow",
            )
        )
        while True:
            choice = input("  Choice [R/S]: ").strip().upper()
            if choice in ("R", "S"):
                break
        if choice == "R":
            resume_path = str(BEST_MODEL_PATH)
    console.print()

    train_env, eval_env, model = animated_startup(console, resume_path=resume_path)

    # Create a separate policy for the render thread — deepcopy of use_sde policies fails
    # because gSDE creates non-leaf tensors. A fresh SAC instance gives an independent policy
    # with the same architecture that safely accepts load_state_dict() weight updates.
    _render_model = SAC(
        policy="MlpPolicy", env=train_env,
        buffer_size=1, use_sde=True,
        policy_kwargs=dict(net_arch=[400, 300], log_std_init=-3),
        verbose=0, device="auto",
    )
    render_thread = AsyncRenderThread(eval_env, _render_model.policy)
    render_thread.start()

    callback = None
    try:
        with Live(
            build_dashboard({}, deque(), deque(), 0),
            console=console,
            refresh_per_second=10,
            screen=True,
            transient=False,
            vertical_overflow="crop",
        ) as live:
            callback = DashboardCallback(live=live, render_thread=render_thread)
            model.learn(
                total_timesteps=TOTAL_TIMESTEPS,
                callback=callback,
                progress_bar=False,
            )
    except KeyboardInterrupt:
        console.print("\n[bold yellow]Training stopped.[/]")
    finally:
        render_thread.stop()
        render_thread.join(timeout=3)
        train_env.close()
        eval_env.close()

    console.print()
    if callback:
        console.print(
            Panel(
                f"[bold green]Training complete![/]\n\n"
                f"  Best reward     [bold bright_green]{callback.best_reward:+.1f}[/]\n"
                f"  Total episodes  [bold white]{callback.n_episodes:,}[/]\n\n"
                f"  Best model  →  [bold cyan]{BEST_MODEL_PATH}.zip[/]\n"
                f"  Checkpoints →  [bold cyan]{CHECKPOINT_DIR}/[/]",
                title="[bold]DONE[/]",
                border_style="green",
                box=rbox.DOUBLE_EDGE,
            )
        )


if __name__ == "__main__":
    main()
