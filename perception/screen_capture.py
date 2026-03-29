import time
import sys
import numpy as np
import mss
import logging

logger = logging.getLogger(__name__)


class GameWindowNotFoundError(Exception):
    """Raised when the target game window cannot be found."""
    pass


def list_open_windows():
    """Returns a list of titles of all currently open visible windows."""
    if sys.platform == "win32":
        try:
            import pygetwindow as gw
            windows = gw.getAllTitles()
            return [w for w in windows if w.strip()]
        except ImportError:
            logger.warning("pygetwindow not installed. Cannot list windows on Windows.")
            return []
    elif sys.platform.startswith("linux"):
        try:
            import subprocess
            output = subprocess.check_output(['wmctrl', '-l'], text=True)
            windows = []
            for line in output.split('\n'):
                if line:
                    parts = line.split(maxsplit=3)
                    if len(parts) >= 4:
                        windows.append(parts[3])
            return windows
        except FileNotFoundError:
            logger.warning("wmctrl not found. Please install wmctrl to list windows on Linux.")
            return []
    else:
        logger.warning(f"OS {sys.platform} not fully supported for window listing.")
        return []


def _find_window_bounds(window_title: str) -> dict:
    """
    Finds the coordinates and dimensions of the target window.
    Separated from the class so it can be called once at init
    instead of every frame.
    """
    if sys.platform == "win32":
        import pygetwindow as gw
        # pygetwindow.getWindowsWithTitle is case-sensitive.
        # We do our own case-insensitive partial match instead.
        all_windows = gw.getAllWindows()
        search_lower = window_title.lower()
        windows = [w for w in all_windows if search_lower in (w.title or "").lower() and w.title.strip()]
        if not windows:
            raise GameWindowNotFoundError(
                f"Could not find window containing '{window_title}'. "
                f"Available windows: {list_open_windows()}"
            )
        # Use the first match
        win = windows[0]
        logger.info(f"Matched window: '{win.title}' ({win.width}x{win.height})")
        # Ensure it's not minimized
        if win.isMinimized:
            try:
                win.restore()
                time.sleep(0.3)
            except Exception:
                pass

        # Clamp to minimum sensible bounds
        w = max(win.width, 100)
        h = max(win.height, 100)
        monitor = {
            "top": win.top,
            "left": win.left,
            "width": w,
            "height": h,
        }
        return monitor

    elif sys.platform.startswith("linux"):
        import subprocess
        try:
            output = subprocess.check_output(
                ['xwininfo', '-name', window_title],
                stderr=subprocess.STDOUT, text=True,
            )
            left, top, width, height = 0, 0, 0, 0
            for line in output.split('\n'):
                if 'Absolute upper-left X:' in line:
                    left = int(line.split(':')[1].strip())
                elif 'Absolute upper-left Y:' in line:
                    top = int(line.split(':')[1].strip())
                elif 'Width:' in line:
                    width = int(line.split(':')[1].strip())
                elif 'Height:' in line:
                    height = int(line.split(':')[1].strip())
            return {"top": top, "left": left, "width": width, "height": height}
        except subprocess.CalledProcessError:
            raise GameWindowNotFoundError(
                f"Could not find window with name '{window_title}' using xwininfo."
            )
    else:
        raise NotImplementedError(f"Screen capture window targeting not implemented for {sys.platform}")


class ScreenCapturer:
    """
    Captures the specified game window continuously at a high frame rate.
    Uses MSS for rapid screen grabs.

    PERF NOTE: _find_window_bounds is called once at init time, NOT every
    frame.  We re-query only every REFRESH_INTERVAL seconds so that if the
    user drags the window we eventually catch up while keeping FPS high.
    """

    REFRESH_INTERVAL = 2.0  # seconds between window-position refreshes

    def __init__(self, window_title: str, target_fps: int = 30):
        self.window_title = window_title
        self.target_fps = target_fps
        self.frame_time = 1.0 / target_fps if target_fps > 0 else 0
        self.monitor = _find_window_bounds(window_title)
        self._last_refresh = time.perf_counter()
        self.mss_ctx = mss.mss()

    def capture_frame(self) -> np.ndarray:
        """Takes a single screenshot of the targeted bounding box."""
        # Refresh window position every N seconds (not every frame!)
        now = time.perf_counter()
        if now - self._last_refresh > self.REFRESH_INTERVAL:
            try:
                self.monitor = _find_window_bounds(self.window_title)
            except GameWindowNotFoundError:
                pass  # stick with last known position
            self._last_refresh = now

        sct_img = self.mss_ctx.grab(self.monitor)
        # mss returns BGRA as numpy array
        return np.array(sct_img)

    def frame_generator(self):
        """Yields frames continuously, respecting target_fps."""
        while True:
            start_time = time.perf_counter()
            frame = self.capture_frame()
            yield frame

            elapsed = time.perf_counter() - start_time
            sleep_time = self.frame_time - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    def close(self):
        """Clean up MSS context."""
        self.mss_ctx.close()
