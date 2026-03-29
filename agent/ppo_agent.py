import os
import time
import logging
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback

from config import Config
from agent.environment import GameEnvironment

logger = logging.getLogger(__name__)

# PPO hyperparameters — documented rationale:
# learning_rate 2.5e-4  : standard for Atari tasks (Mnih et al.)
# n_steps       512     : rollout length per env per update
# batch_size    128     : must divide n_steps * n_envs evenly
# n_epochs      4       : PPO internally loops this many times per update
# gamma         0.99    : discount factor
# gae_lambda    0.95    : GAE advantage estimator smoothing
# clip_range    0.1     : PPO trust-region clip
# ent_coef      0.01    : entropy bonus to encourage exploration
# vf_coef       0.5     : value-function loss weight
# max_grad_norm 0.5     : gradient clipping
PPO_CONFIG = {
    "policy": "CnnPolicy",
    "learning_rate": 2.5e-4,
    "n_steps": 512,
    "batch_size": 128,
    "n_epochs": 4,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.1,
    "ent_coef": 0.01,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
    "verbose": 0,                # 0 = silent; we log ourselves via the callback
}


class GhostDriverCallback(BaseCallback):
    """
    Custom SB3 callback that:
    - Streams training stats to the dashboard shared state every N steps
    - Logs episode rewards and mean reward to console
    - Saves model checkpoints periodically
    """

    def __init__(self, config: Config, verbose=0):
        super().__init__(verbose)
        self.config = config
        self.episode_rewards = []
        self.current_episode_reward = 0.0
        self._start_time = time.perf_counter()
        self._last_checkpoint_step = 0

    def _on_step(self) -> bool:
        # Accumulate reward
        reward = self.locals["rewards"][0]
        done = self.locals["dones"][0]

        self.current_episode_reward += reward

        if done:
            self.episode_rewards.append(self.current_episode_reward)
            self.current_episode_reward = 0.0

        # Push stats to shared state every N steps
        if self.num_timesteps % self.config.stream_interval_steps == 0:
            self._stream_stats()

        # Periodic checkpoint saving
        if (self.num_timesteps - self._last_checkpoint_step) >= self.config.checkpoint_freq:
            self._save_checkpoint()
            self._last_checkpoint_step = self.num_timesteps

        return True

    def _stream_stats(self):
        """Push live metrics to the dashboard shared state."""
        try:
            from dashboard.shared_state import state

            n_eps = len(self.episode_rewards)
            mean_100 = (
                sum(self.episode_rewards[-100:]) / min(100, n_eps)
                if n_eps > 0
                else 0.0
            )

            elapsed = time.perf_counter() - self._start_time
            fps = self.num_timesteps / max(elapsed, 1e-6)

            state.update(
                episode=n_eps,
                total_steps=self.num_timesteps,
                episode_reward=self.current_episode_reward,
                mean_reward_100=mean_100,
                fps=round(fps, 1),
                reward_history=list(self.episode_rewards[-100:]),
            )

            if n_eps > 0 and n_eps % 5 == 0:
                logger.info(
                    f"Step {self.num_timesteps:,} | Episodes {n_eps} | "
                    f"Mean(100) {mean_100:.2f} | FPS {fps:.1f}"
                )
        except Exception as e:
            logger.debug(f"Stream update failed: {e}")

    def _save_checkpoint(self):
        """Save a model checkpoint."""
        try:
            path = os.path.join(
                self.config.checkpoint_dir,
                f"checkpoint_{self.num_timesteps}",
            )
            self.model.save(path)
            logger.info(f"Checkpoint saved: {path}.zip")
        except Exception as e:
            logger.warning(f"Failed to save checkpoint: {e}")


class PPOAgent:
    """Wraps environment creation and PPO training loop."""

    def __init__(self, config: Config):
        self.config = config
        self.env_fn = lambda: GameEnvironment(config=self.config)
        self.vec_env = DummyVecEnv([self.env_fn])
        self.model = None

    def load_or_create(self):
        """Loads a checkpoint if specified; otherwise creates a new model."""
        if self.config.resume_from and os.path.exists(self.config.resume_from):
            logger.info(f"Resuming model from {self.config.resume_from}")
            self.model = PPO.load(self.config.resume_from, env=self.vec_env)
        else:
            logger.info("Initializing new PPO model with CnnPolicy.")
            self.model = PPO(env=self.vec_env, **PPO_CONFIG)

    def train(self):
        """Starts the PPO training loop."""
        if not self.model:
            self.load_or_create()

        os.makedirs(self.config.checkpoint_dir, exist_ok=True)
        callback = GhostDriverCallback(config=self.config)

        logger.info(f"Starting training for {self.config.total_timesteps:,} timesteps...")

        try:
            self.model.learn(
                total_timesteps=self.config.total_timesteps,
                callback=callback,
                reset_num_timesteps=not bool(self.config.resume_from),
            )
        except KeyboardInterrupt:
            logger.warning("Training interrupted manually.")
        finally:
            save_path = os.path.join(self.config.checkpoint_dir, "final_model_checkpoint")
            self.model.save(save_path)
            logger.info(f"Saved final checkpoint to {save_path}.zip")
