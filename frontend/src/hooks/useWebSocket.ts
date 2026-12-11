import { useCallback, useEffect, useRef, useState } from 'react';
import type { WSDetectionMessage, WSMessage } from '../types';
import { WS_URL } from '../services/api';

type Status = 'idle' | 'connecting' | 'connected' | 'disconnected' | 'error';

interface UseWebSocketReturn {
  status: Status;
  lastDetection: WSDetectionMessage | null;
  sendFrame: (base64: string, conf?: number) => void;
  connect: () => void;
  disconnect: () => void;
}

export const useWebSocket = (): UseWebSocketReturn => {
  const wsRef = useRef<WebSocket | null>(null);
  const [status, setStatus] = useState<Status>('idle');
  const [lastDetection, setLastDetection] = useState<WSDetectionMessage | null>(null);

  const connect = useCallback(() => {
    if (wsRef.current?.readyState === WebSocket.OPEN) return;

    setStatus('connecting');
    const ws = new WebSocket(`${WS_URL}/ws/live`);
    wsRef.current = ws;

    ws.onopen = () => setStatus('connected');

    ws.onmessage = (e) => {
      try {
        const msg: WSMessage = JSON.parse(e.data);
        if (msg.type === 'detection') {
          setLastDetection(msg as WSDetectionMessage);
        }
      } catch {
        // ignore parse errors
      }
    };

    ws.onerror = () => setStatus('error');
    ws.onclose = () => {
      setStatus('disconnected');
      wsRef.current = null;
    };
  }, []);

  const disconnect = useCallback(() => {
    wsRef.current?.close();
    wsRef.current = null;
    setStatus('idle');
    setLastDetection(null);
  }, []);

  const sendFrame = useCallback((base64: string, conf = 0.25) => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: 'frame', data: base64, conf }));
    }
  }, []);

  useEffect(() => () => wsRef.current?.close(), []);

  return { status, lastDetection, sendFrame, connect, disconnect };
};
