<div align="center">
  
  # GHOSTDRIVER

  *Give it any game. Give it no instructions. Come back in an hour.*

  <!-- REPLACE_WITH_HERO_GIF -->
  *(Insert training demo GIF here)*

</div>

---

## What It Does

GhostDriver is a completely autonomous reinforcement learning agent that beats 2D games by looking at the screen. It interacts with the computer exactly like a human does: capturing pixels from the game window and sending physical keystrokes back. It requires **zero API access, zero memory hooks, and zero pre-recorded data**; it dynamically infers when it scores a point using computer vision and learns to optimize that signal in real-time.

## Why It's Hard

General game-playing from raw pixels without an explicit programmatic reward signal is a historically open research problem. Traditional reinforcement learning (like OpenAI Gym) relies on a clean, synchronous loop where the game actively hands the agent a number (the reward). GhostDriver steps outside the sandbox. It must asynchronously rip frames from a live Windows/Linux desktop, parse unstructured score digits via OCR or visual delta, and map visual causality to asynchronous physical keystrokes without triggering anti-cheat mechanisms—all in real-time on local hardware.

## Architecture

```text
┌─────────────────────────────────────────────────────┐
│                  GHOSTDRIVER SYSTEM                  │
│                                                     │
│  ┌──────────┐    ┌──────────┐    ┌──────────────┐  │
│  │  LAYER 1 │───▶│  LAYER 2 │───▶│   LAYER 3    │  │
│  │Perception│    │RL Agent  │    │Action        │  │
│  │(CV)      │◀───│(PPO)     │    │Execution     │  │
│  └──────────┘    └──────────┘    └──────────────┘  │
│        │               │                           │
│        └───────────────┼───────────────────────────│
│                        ▼                           │
│               ┌──────────────┐                     │
│               │  LAYER 4     │                     │
│               │Live Dashboard│                     │
│               │(React UI)    │                     │
│               └──────────────┘                     │
└─────────────────────────────────────────────────────┘
```

## Quick Start (Under 5 Minutes)

We'll use the classic Chrome Dinosaur game as our testing ground.

1. **Open the Game**
   Open Chrome and navigate to `chrome://dino`. Press Space so the game starts and the window is active.
   
2. **Setup the Environment**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
   *(Note: EasyOCR will download its weights automatically on the first run).*

3. **Start the Dashboard**
   ```bash
   cd dashboard/frontend
   npm install
   npm run dev
   ```
   *Dashboard runs on `http://localhost:5173`.*

4. **Launch the Agent**
   ```bash
   # Return to root directory
   python main.py --game dino
   ```
   
> **SAFETY FIRST:** GhostDriver controls your physical keyboard. If it clicks somewhere it shouldn't, press **`F12`** at any time to trigger an emergency hard-stop.

## How to Add a New Game

GhostDriver can learn any 2D game by writing a simple JSON profile to tell the vision system where to look.

1. Run the interactive builder: `python main.py --new-profile`
2. This creates a configuration in `games/profiles/`.
3. Open the generated JSON and define your `reward_strategy`. You can use `ocr` to read score text, `delta` to check for visual changes in a region, or `auto` for pure survival.
4. Launch training: `python main.py --game <your_profile>`

## How It Works

- **Layer 1: Perception:** Uses `mss` for high-throughput localized screen capture. Frames are down-scaled to 84x84 grayscale (following Atari standards). `EasyOCR` extracts real-time rewards asynchronously.
- **Layer 2: RL Agent:** Wraps the screen capturer in a custom Gymnasium environment and trains a Proximal Policy Optimization (PPO) model using `stable-baselines3`.
- **Layer 3: Action Execution:** Maps continuous neural network outputs back into discrete OS keystrokes using direct input hooks (`pydirectinput` / `pyautogui`). Includes jitter variance to appear fundamentally human.
- **Layer 4: Dashboard:** A FastAPI backend streams high-frequency JSON telemetry over WebSockets to a React frontend, mapping live convolutions to a Bloomberg-style telemetry dashboard. 

## Limitations

- Computations are incredibly heavy; CUDA-enabled GPUs are heavily recommended. CPU training is supported but an order of magnitude slower.
- 3D spatial environments (like Minecraft or Call of Duty) will rapidly diverge since 84x84 CNN layers struggle with 3D viewpoint rotational variance. GhostDriver is strictly designed for 2D logic.
- The OCR strategy can be brittle if game fonts are heavily stylized or change position on the screen.

## Literature & Inspiration

This architecture expands upon seminal reinforcement learning research:
- *Mnih et al. (2015).* Human-level control through deep reinforcement learning (DeepMind DQN Atari).
- *Schulman et al. (2017).* Proximal Policy Optimization Algorithms (OpenAI PPO).

## License

MIT License. See `LICENSE` for more details.
