from dataclasses import dataclass
from typing import Tuple

@dataclass
class Config:
    # === GAME ===
    game_profile: str = "games/profiles/dino.json"  # Path to game profile
    window_title: str = ""                            # Override profile window title
    
    # === CAPTURE ===
    capture_fps: int = 30                # Target capture FPS
    frame_skip: int = 4                  # Agent acts every N frames
    frame_size: Tuple[int, int] = (84, 84)         # Observation size (standard Atari)
    frame_stack_size: int = 4            # Frames stacked as observation
    
    # === REWARD ===
    reward_strategy: str = "auto"        # "auto", "ocr", "delta", "health", "gameover"
    reward_clip: float = 1.0             # Clip rewards to [-1, 1] range (standard practice)
    gameover_penalty: float = -100.0     # Reward on game over detection
    
    # === TRAINING ===
    total_timesteps: int = 1_000_000     # Total training steps
    checkpoint_freq: int = 10_000        # Save model every N steps
    checkpoint_dir: str = "checkpoints/" # Where to save models
    resume_from: str = ""                # Path to checkpoint to resume from
    
    # === ACTION ===
    action_space_name: str = "runner"    # Named action space preset
    action_delay_ms: int = 50            # Wait after action before next capture
    input_jitter_ms: int = 10            # Random timing jitter on inputs
    
    # === SAFETY ===
    emergency_stop_key: str = "F12"      # Key to immediately halt agent
    focus_guard: bool = True             # Only act when game window is focused
    max_input_rate: int = 20             # Max inputs per second
    
    # === DASHBOARD ===
    dashboard_port: int = 8765           # WebSocket port
    api_port: int = 8000                 # FastAPI port
    stream_interval_steps: int = 10      # Send dashboard update every N steps
