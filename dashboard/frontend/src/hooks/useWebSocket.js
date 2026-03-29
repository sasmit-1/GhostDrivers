import { useState, useEffect, useRef, useCallback } from 'react';

const RECONNECT_DELAY = 2000; // ms between reconnect attempts

export function useWebSocket(url = 'ws://127.0.0.1:8000/stream') {
  const [data, setData] = useState(null);
  const [isConnected, setIsConnected] = useState(false);
  const ws = useRef(null);
  const reconnectTimer = useRef(null);

  const connect = useCallback(() => {
    // Clean up any previous connection
    if (ws.current) {
      try { ws.current.close(); } catch (_) { /* ignore */ }
    }

    const socket = new WebSocket(url);
    ws.current = socket;

    socket.onopen = () => {
      console.log('Connected to GhostDriver stream');
      setIsConnected(true);
    };

    socket.onmessage = (event) => {
      try {
        const payload = JSON.parse(event.data);
        setData(payload);
      } catch (err) {
        console.error('Failed to parse WebSocket message', err);
      }
    };

    socket.onclose = () => {
      console.log('Disconnected – reconnecting in', RECONNECT_DELAY, 'ms');
      setIsConnected(false);
      // Auto-reconnect
      reconnectTimer.current = setTimeout(connect, RECONNECT_DELAY);
    };

    socket.onerror = () => {
      // Swallow – onclose will fire immediately after
    };
  }, [url]);

  useEffect(() => {
    connect();
    return () => {
      clearTimeout(reconnectTimer.current);
      if (ws.current) ws.current.close();
    };
  }, [connect]);

  return { data, isConnected };
}
