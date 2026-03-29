import json
import asyncio
import logging
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from config import Config
from dashboard.shared_state import state

logger = logging.getLogger(__name__)

app = FastAPI(title="GhostDriver Live Dashboard Backend")

# Allowing all origins since this runs purely locally on the dev machine
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

active_websockets = []

@app.get("/status")
def get_status():
    return {"status": "running" if not state.stats["is_paused"] else "paused"}

@app.get("/config")
def get_config():
    return state.get_all()

@app.post("/pause")
def pause():
    state.update(is_paused=True)
    return {"status": "paused"}

@app.post("/resume")
def resume():
    state.update(is_paused=False)
    return {"status": "running"}

@app.post("/stop")
def stop():
    state.update(is_paused=True)
    return {"status": "stopped"}

@app.websocket("/stream")
async def websocket_stream(websocket: WebSocket):
    await websocket.accept()
    active_websockets.append(websocket)
    try:
        while True:
            # Broadcast stats roughly 5 times a second
            await asyncio.sleep(0.2)
            data = state.get_all()
            # JSON-serialize the snapshot; skip current_frame
            # if it's None to avoid serialization issues
            safe_data = {}
            for k, v in data.items():
                if v is None:
                    safe_data[k] = None
                elif isinstance(v, list):
                    safe_data[k] = list(v)  # copy to avoid mutation during serialization
                else:
                    safe_data[k] = v
            await websocket.send_text(json.dumps(safe_data))
    except WebSocketDisconnect:
        pass
    except Exception as e:
        # Catch all websocket-related errors (ConnectionClosedOK, etc.)
        logger.debug(f"WebSocket connection closed: {e}")
    finally:
        if websocket in active_websockets:
            active_websockets.remove(websocket)

def run_server(config: Config):
    """Entry point for the thread running the dashboard server."""
    logger.info(f"Starting Dashboard API on port {config.api_port}")
    uvicorn.run(app, host="127.0.0.1", port=config.api_port, log_level="warning")
