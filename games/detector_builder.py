import json
import os
import cv2
import mss
import pygetwindow as gw
from perception.screen_capture import list_open_windows
from rich.console import Console

console = Console()

def build_profile():
    console.print("[bold green]GhostDriver Profile Builder[/bold green]")
    windows = list_open_windows()
    console.print("\n[bold]Available Windows:[/bold]")
    for i, w in enumerate(windows):
        console.print(f"[{i}] {w}")
        
    choice = console.input("\n[bold]Select a window number (or type title manually): [/bold]")
    try:
        title = windows[int(choice)]
    except (ValueError, IndexError):
        title = choice
        
    game_name = console.input("[bold]Enter a short name for this game profile (e.g. mario): [/bold]")
    
    console.print("\n[bold]Reward Strategy Options:[/bold]")
    console.print("  - [bold cyan]ocr[/bold cyan]: Read score digits from the screen.")
    console.print("  - [bold cyan]delta[/bold cyan]: Detect visual changes in a region.")
    console.print("  - [bold cyan]auto[/bold cyan]: Just use survival time.")
    strategy = console.input("[bold]Strategy: [/bold]")
    
    profile = {
        "game_name": game_name,
        "window_title": title,
        "reward_strategy": strategy,
        "score_region": [0.0, 0.0, 1.0, 1.0], # Placeholder bounds
        "action_space": "custom",
        "frame_skip": 4,
        "notes": "Generated interactively."
    }
    
    os.makedirs('games/profiles', exist_ok=True)
    out_path = f"games/profiles/{game_name}.json"
    with open(out_path, 'w') as f:
        json.dump(profile, f, indent=4)
        
    console.print(f"\n[bold green]Profile saved to {out_path}![/bold green]")
    console.print("You should now edit this JSON file manually to refine the score_region and action_space.")

if __name__ == "__main__":
    build_profile()
