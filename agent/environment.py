import time
import logging
import json
import os
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from config import Config
from perception.screen_capture import ScreenCapturer, GameWindowNotFoundError
from perception.frame_processor import FrameProcessor
from perception.reward_detector import RewardDetector
from agent.frame_stack import FrameStack
from agent.action_space import ACTION_SPACES
from executor.input_controller import InputController

logger = logging.getLogger(__name__)


class GameEnvironment(gym.Env):
    """
    Custom Gym environment that treats any game window as an RL environment.

    Observation space: Box(0, 255, shape=(4, 84, 84), dtype=np.uint8)
      — Stack of last 4 grayscale 84x84 frames

    Action space: Discrete(N) where N is defined by the game profile

    Reward: Float from RewardDetector
    Done:   Boolean from RewardDetector game-over detection
    """

    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(self, config: Config, render_mode=None):
        super().__init__()
        self.config = config
        self.render_mode = render_mode
        self.step_count = 0

        # ---- Load game profile ---- #
        self.game_profile = {}
        profile_path = config.game_profile
        if profile_path and os.path.exists(profile_path):
            with open(profile_path, 'r') as f:
                self.game_profile = json.load(f)
            logger.info(f"Loaded game profile: {self.game_profile.get('game_name', 'unknown')}")

        # Window title: CLI override > profile > fallback "dino"
        self.window_title = (
            config.window_title
            or self.game_profile.get("window_title", "")
            or "dino"
        )
        logger.info(f"Targeting window title: '{self.window_title}'")

        # Action space from profile or config
        action_name = self.game_profile.get("action_space", config.action_space_name)
        self.action_mapping = ACTION_SPACES.get(action_name, ACTION_SPACES["jump_only"])
        num_actions = len(self.action_mapping)
        self.action_space = spaces.Discrete(num_actions)

        # Observation space — uint8 images so SB3 CnnPolicy is happy
        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=(config.frame_stack_size, config.frame_size[0], config.frame_size[1]),
            dtype=np.uint8,
        )

        # ---- Instantiate Components ---- #
        try:
            self.capturer = ScreenCapturer(
                window_title=self.window_title,
                target_fps=config.capture_fps,
            )
        except GameWindowNotFoundError as e:
            logger.error(str(e))
            raise

        self.processor = FrameProcessor(target_size=config.frame_size)
        self.frame_stack = FrameStack(
            keep=config.frame_stack_size,
            frame_shape=config.frame_size,
        )
        self.input_controller = InputController(
            action_space=self.action_mapping,
            max_rate=config.max_input_rate,
            jitter_ms=config.input_jitter_ms,
            window_title=self.window_title,
        )
        self.reward_detector = RewardDetector(
            strategy=self.game_profile.get("reward_strategy", config.reward_strategy),
            profile_path=profile_path,
        )

        # Shared State (for websocket streaming dashboard)
        self.current_frame = None
        self._dashboard_push_counter = 0

    # ------------------------------------------------------------------ #
    #  step()                                                             #
    # ------------------------------------------------------------------ #
    def step(self, action: int) -> tuple:
        """Execute action, wait, capture, detect reward, return obs."""
        # 1. Execute action
        self.input_controller.execute(action)

        # 2. Wait for game to respond visually
        if self.config.action_delay_ms > 0:
            time.sleep(self.config.action_delay_ms / 1000.0)

        # 3. Capture & process
        raw_frame = self.capturer.capture_frame()
        self.current_frame = raw_frame
        processed_frame = self.processor.process(raw_frame)
        self.frame_stack.append(processed_frame)

        # 4. Reward & done
        reward, is_terminated = self.reward_detector.detect_reward_and_done(raw_frame)
        total_reward = float(np.clip(reward, -self.config.reward_clip, self.config.reward_clip))

        # 5. Truncation timeout
        self.step_count += 1
        is_truncated = self.step_count > 10_000

        observation = self.frame_stack.get_stack()
        info = {}

        # Push every 5th step so we don't block training
        self._dashboard_push_counter += 1
        if self._dashboard_push_counter % 5 == 0:
            self._push_dashboard_frame()

        return observation, total_reward, is_terminated, is_truncated, info

    # ------------------------------------------------------------------ #
    #  reset()                                                            #
    # ------------------------------------------------------------------ #
    def reset(self, seed=None, options=None) -> tuple:
        super().reset(seed=seed)
        self.step_count = 0

        # Send restart key (space for dino, configurable per profile)
        logger.info("Resetting environment – sending restart key.")
        self.input_controller.execute(0)  # first action in mapping (usually space)
        time.sleep(0.5)

        # Clear stacks
        self.frame_stack.reset()
        self.reward_detector.reset()

        # Fill initial frame stack
        for _ in range(self.config.frame_stack_size):
            raw_frame = self.capturer.capture_frame()
            self.current_frame = raw_frame
            processed = self.processor.process(raw_frame)
            self.frame_stack.append(processed)
            time.sleep(0.05)

        self._push_dashboard_frame()
        observation = self.frame_stack.get_stack()
        return observation, {}

    # ------------------------------------------------------------------ #
    #  Dashboard helper                                                   #
    # ------------------------------------------------------------------ #
    def _push_dashboard_frame(self):
        """Encode & push current frame to the shared state for dashboard."""
        try:
            from dashboard.shared_state import state
            if self.current_frame is not None:
                import cv2
                import base64
                small = cv2.resize(self.current_frame, (84, 84))
                _, buffer = cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, 50])
                b64 = base64.b64encode(buffer).decode('utf-8')
                state.update(current_frame=b64)
        except Exception:
            pass

    def render(self):
        if self.render_mode == "rgb_array":
            return self.current_frame

    def close(self):
        self.capturer.close()
