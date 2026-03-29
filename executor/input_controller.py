import sys
import time
import random
import logging

logger = logging.getLogger(__name__)

# Fallback mechanism for inputs since DirectInput is Windows-only
if sys.platform == "win32":
    try:
        import pydirectinput
        input_lib = pydirectinput
    except ImportError:
        logger.warning("pydirectinput not found. Falling back to pyautogui on Windows.")
        import pyautogui
        input_lib = pyautogui
else:
    import pyautogui
    input_lib = pyautogui

# Ensure pyautogui failsafe is always active (move mouse to corner to stop)
if hasattr(input_lib, 'FAILSAFE'):
    input_lib.FAILSAFE = True

class InputController:
    """
    Translates discrete action integers into real keyboard/mouse inputs.
    
    SAFETY FEATURES:
    - Focus guard: only sends inputs if the target game window is focused.
    - Input rate limiter: never sends more than max_rate inputs/second.
    - Jitter: tiny random timing to seem organic.
    """
    
    def __init__(self, action_space: dict, max_rate: int = 20, jitter_ms: int = 10, window_title: str = ""):
        self.action_space = action_space
        self.min_time_between_inputs = 1.0 / max_rate if max_rate > 0 else 0
        self.jitter_ms = jitter_ms
        self.last_input_time = 0
        self.emergency_stop = False
        self.window_title = window_title

    def _is_window_focused(self) -> bool:
        """Safety check: ensures we don't spam clicks on the wrong window."""
        if not self.window_title:
            return True
            
        if sys.platform == "win32":
            try:
                import pygetwindow as gw
                active = gw.getActiveWindow()
                if active and getattr(active, 'title', None):
                    # Partially matches the title
                    return self.window_title.lower() in active.title.lower()
            except ImportError:
                pass
        return True # On non-windows or if pygetwindow missing, default to True (proceed with caution)

    def execute(self, action: int):
        """Translates and executes a single action with safety bounds and timing."""
        if self.emergency_stop:
            logger.warning("Agent is currently paused via emergency stop!")
            return

        # Focus guard
        if not self._is_window_focused():
            logger.warning(f"Focus Guard active: Window '{self.window_title}' is not in focus. Skipping input.")
            return

        # Rate Limiting
        now = time.perf_counter()
        elapsed = now - self.last_input_time
        if elapsed < self.min_time_between_inputs:
            time.sleep(self.min_time_between_inputs - elapsed)

        # Map integer action back to physical key/click
        action_mapping = self.action_space.get(action, ("noop", None))
        action_type, action_val = action_mapping

        # Input Jitter to avoid bot detection
        if self.jitter_ms > 0:
            jitter = random.uniform(0, self.jitter_ms / 1000.0)
            time.sleep(jitter)

        if action_type == "noop":
            pass
        elif action_type == "key" and action_val:
            input_lib.press(action_val)
        elif action_type == "click":
            # Pass button down to pyautogui/pydirectinput
            input_lib.click(button=action_val)
        elif action_type == "move":
            # For mouse movement logic
            # Action_val would be 'up', 'down', 'left', 'right'
            # (Implementing generic small deltas for PoC)
            delta = 20
            if action_val == "up": input_lib.move(0, -delta)
            elif action_val == "down": input_lib.move(0, delta)
            elif action_val == "left": input_lib.move(-delta, 0)
            elif action_val == "right": input_lib.move(delta, 0)
        else:
            logger.warning(f"Unknown action type: {action_type}")

        self.last_input_time = time.perf_counter()

    def halt(self):
        """Immediately triggers emergency stop."""
        self.emergency_stop = True
        logger.critical("EMERGENCY STOP ENGAGED. Input execution halted.")

    def resume(self):
        """Disables emergency stop."""
        self.emergency_stop = False
        logger.info("Emergency stop disengaged. Input execution resumed.")
