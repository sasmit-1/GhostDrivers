"""
GhostDriver — RL agent that learns any game from pixels alone.

Usage:
    python main.py --game dino              # Use dino profile
    python main.py --game dino --resume     # Resume from latest checkpoint
    python main.py --list-windows           # List all open windows
    python main.py --new-profile            # Interactive profile creator
"""
import argparse
import logging
import os
import json
import sys
import time

from rich.logging import RichHandler
from config import Config
from perception.screen_capture import list_open_windows

# Setup beautiful logging
logging.basicConfig(
    level="INFO",
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(rich_tracebacks=True)],
)
logger = logging.getLogger("ghostdriver")


def main():
    parser = argparse.ArgumentParser(
        description="GhostDriver — RL agent that learns any game from pixels alone."
    )
    parser.add_argument("--game", type=str, default="dino", help="Name of the game profile to use")
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint")
    parser.add_argument("--list-windows", action="store_true", help="List all open windows")
    parser.add_argument("--new-profile", action="store_true", help="Open interactive profile creator")

    args = parser.parse_args()

    # ---- List windows ---- #
    if args.list_windows:
        logger.info("Listing all open windows:")
        for w in list_open_windows():
            print(f"  - {w}")
        return

    # ---- Interactive profile builder ---- #
    if args.new_profile:
        from games.detector_builder import build_profile
        build_profile()
        return

    # ---- Build config ---- #
    config = Config()

    # Resolve game profile path
    profile_path = f"games/profiles/{args.game}.json"
    if os.path.exists(profile_path):
        config.game_profile = profile_path
        with open(profile_path, 'r') as f:
            profile = json.load(f)
        # Override config from profile
        if profile.get("window_title"):
            config.window_title = profile["window_title"]
        if profile.get("action_space"):
            config.action_space_name = profile["action_space"]
        if profile.get("reward_strategy"):
            config.reward_strategy = profile["reward_strategy"]
        if profile.get("frame_skip"):
            config.frame_skip = profile["frame_skip"]
        logger.info(f"Loaded profile '{args.game}' → window='{config.window_title}'")
    else:
        logger.warning(f"Profile not found at {profile_path}. Using defaults.")

    # ---- Resume from checkpoint ---- #
    if args.resume:
        checkpoint = os.path.join(config.checkpoint_dir, "final_model_checkpoint.zip")
        if os.path.exists(checkpoint):
            config.resume_from = checkpoint
            logger.info(f"Will resume from {checkpoint}")
        else:
            logger.error(f"Checkpoint not found: {checkpoint}")
            return

    # ------------------------------------------------------------------ #
    #  Launch                                                             #
    # ------------------------------------------------------------------ #
    try:
        import threading
        from dashboard.server import run_server

        # 1. Start dashboard API server (background daemon thread)
        logger.info("Starting Dashboard Backend on http://127.0.0.1:8000 ...")
        api_thread = threading.Thread(target=run_server, args=(config,), daemon=True)
        api_thread.start()

        # 2. Emergency stop hook (F12)
        try:
            import keyboard
            import _thread

            def emergency_stop():
                logger.critical(f"EMERGENCY STOP ({config.emergency_stop_key})")
                from dashboard.shared_state import state
                state.update(is_paused=True)
                _thread.interrupt_main()

            keyboard.add_hotkey(config.emergency_stop_key, emergency_stop)
            logger.info(f"Emergency stop registered on {config.emergency_stop_key}")
        except ImportError:
            logger.warning("'keyboard' module not available — F12 stop disabled. Use Ctrl+C instead.")

        # 3. Create & start agent
        from agent.ppo_agent import PPOAgent

        agent = PPOAgent(config=config)
        agent.load_or_create()
        logger.info(
            f"Agent ready. Open http://localhost:5173/ for the live dashboard. "
            f"Press {config.emergency_stop_key} or Ctrl+C to stop."
        )
        agent.train()

    except KeyboardInterrupt:
        logger.warning("Stopped by user.")
    except Exception as e:
        logger.exception(f"Fatal error: {e}")


if __name__ == "__main__":
    main()
