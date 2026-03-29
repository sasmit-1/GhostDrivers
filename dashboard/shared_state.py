import threading
import json
from typing import Dict, Any


def _json_safe(obj):
    """Recursively convert numpy types and other non-JSON-serializable objects."""
    import numpy as np
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    return obj


class SharedState:
    """Thread-safe singleton to share data between the RL agent and the Dashboard server."""
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(SharedState, cls).__new__(cls)
                cls._instance._init()
        return cls._instance

    def _init(self):
        self.lock = threading.Lock()
        self.stats: Dict[str, Any] = {
            "episode": 0,
            "total_steps": 0,
            "episode_reward": 0.0,
            "mean_reward_100": 0.0,
            "entropy": 0.0,
            "value_loss": 0.0,
            "policy_loss": 0.0,
            "fps": 0.0,
            "current_frame": None,  # base64 string or None
            "action_distribution": [],
            "reward_history": [],
            "is_paused": False,
        }

    def update(self, **kwargs):
        with self.lock:
            for k, v in kwargs.items():
                if k in self.stats:
                    self.stats[k] = _json_safe(v)

    def get_all(self) -> Dict[str, Any]:
        with self.lock:
            # Return a deep copy that is guaranteed JSON-serializable
            return _json_safe(self.stats.copy())


# Global accessor
state = SharedState()
