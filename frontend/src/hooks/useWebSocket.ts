import { useCallback, useEffect, useRef, useState } from 'react';
import type { WSDetectionMessage, WSMessage } from '../types';
import { WS_URL } from '../services/api';

export type SocketStatus = 'idle' | 'connecting' | 'connected' | 'disconnected' | 'error';

/**
 * Live detection socket. Sends one frame at a time and waits for the answer
 * before the next one (`busy`), so frames never pile up on a slow CPU.
 */
export const useWebSocket = () => {
  const wsRef = useRef<WebSocket | null>(null);
  const busyRef = useRef(false);
  const [status, setStatus] = useState<SocketStatus>('idle');
  const [lastDetection, setLastDetection] = useState<WSDetectionMessage | null>(null);
  const [error, setError] = useState<string | null>(null);

  const connect = useCallback(() => {
    const current = wsRef.current;
    if (current && (current.readyState === WebSocket.OPEN || current.readyState === WebSocket.CONNECTING)) return;

    setStatus('connecting');
    setError(null);
    const ws = new WebSocket(`${WS_URL}/ws/live`);
    wsRef.current = ws;
    busyRef.current = false;

    ws.onopen = () => setStatus('connected');
    ws.onmessage = e => {
      let msg: WSMessage;
      try {
        msg = JSON.parse(e.data);
      } catch {
        return;
      }
      if (msg.type === 'detection') {
        busyRef.current = false;
        setLastDetection(msg);
      } else if (msg.type === 'error') {
        busyRef.current = false;
        setError(msg.message);
      }
    };
    ws.onerror = () => {
      setStatus('error');
      setError('Cannot connect to the live detection server.');
    };
    ws.onclose = () => {
      if (wsRef.current === ws) {
        wsRef.current = null;
        setStatus(s => (s === 'error' ? s : 'disconnected'));
      }
      busyRef.current = false;
    };
  }, []);

  const disconnect = useCallback(() => {
    const ws = wsRef.current;
    wsRef.current = null;
    ws?.close();
    busyRef.current = false;
    setStatus('idle');
    setLastDetection(null);
  }, []);

  /** Returns false when the previous frame is still being processed. */
  const sendFrame = useCallback((base64: string, conf = 0.25): boolean => {
    const ws = wsRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN || busyRef.current) return false;
    busyRef.current = true;
    ws.send(JSON.stringify({ type: 'frame', data: base64, conf }));
    return true;
  }, []);

  useEffect(() => () => wsRef.current?.close(), []);

  return { status, lastDetection, error, sendFrame, connect, disconnect };
};
