import axios from 'axios';
import type {
  AnalyticsResponse,
  CameraStatus,
  DetectionResponse,
  HealthResponse,
  HistoryEntry,
  ModelInfoResponse,
  SystemInfoResponse,
  TrafficControlResponse,
} from '../types';

const BASE_URL = import.meta.env.VITE_API_URL ?? 'http://localhost:8000';

export const WS_URL = import.meta.env.VITE_WS_URL ?? 'ws://localhost:8000';

const api = axios.create({
  baseURL: BASE_URL,
  timeout: 120_000,
});

// ── Health ─────────────────────────────────────────────────
export const fetchHealth = (): Promise<HealthResponse> =>
  api.get('/api/health').then(r => r.data);

// ── Model info ─────────────────────────────────────────────
export const fetchModelInfo = (): Promise<ModelInfoResponse> =>
  api.get('/api/model/info').then(r => r.data);

// ── System info ────────────────────────────────────────────
export const fetchSystemInfo = (): Promise<SystemInfoResponse> =>
  api.get('/api/system/info').then(r => r.data);

// ── Image inference ────────────────────────────────────────
export const detectImage = (
  file: File,
  conf = 0.25,
  onProgress?: (pct: number) => void
): Promise<DetectionResponse> => {
  const form = new FormData();
  form.append('file', file);
  form.append('conf', String(conf));
  return api
    .post('/api/predict/image', form, {
      onUploadProgress: e => {
        if (onProgress && e.total) {
          onProgress(Math.round((e.loaded / e.total) * 100));
        }
      },
    })
    .then(r => r.data);
};

// ── Video inference (NDJSON streaming) ────────────────────
export const streamVideoDetection = async (
  file: File,
  conf = 0.25,
  frameSkip = 2,
  onFrame: (frame: Record<string, unknown>) => void,
  onDone?: () => void,
  signal?: AbortSignal
): Promise<void> => {
  const form = new FormData();
  form.append('file', file);
  form.append('conf', String(conf));
  form.append('frame_skip', String(frameSkip));

  const resp = await fetch(`${BASE_URL}/api/predict/video`, {
    method: 'POST',
    body: form,
    signal,
  });

  if (!resp.ok || !resp.body) {
    const text = await resp.text();
    throw new Error(`Video processing failed: ${text}`);
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split('\n');
    buffer = lines.pop() ?? '';
    for (const line of lines) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      try {
        const parsed = JSON.parse(trimmed);
        onFrame(parsed);
      } catch {
        // skip malformed line
      }
    }
  }
  onDone?.();
};

// ── Analytics ──────────────────────────────────────────────
export const fetchAnalytics = (): Promise<AnalyticsResponse> =>
  api.get('/api/analytics').then(r => r.data);

export const fetchHistory = (limit = 100): Promise<{ entries: HistoryEntry[]; total_count: number }> =>
  api.get('/api/detections/history', { params: { limit } }).then(r => r.data);

// ── Cameras ────────────────────────────────────────────────
export const fetchCameras = (): Promise<{ cameras: CameraStatus[] }> =>
  api.get('/api/cameras').then(r => r.data);

export const addCamera = (payload: {
  name: string;
  location: string;
  source: string;
  is_demo?: boolean;
}): Promise<CameraStatus> =>
  api.post('/api/cameras', payload).then(r => r.data);

export const removeCamera = (id: string): Promise<{ removed: string }> =>
  api.delete(`/api/cameras/${id}`).then(r => r.data);

// ── Traffic control ────────────────────────────────────────
export const fetchTrafficControl = (): Promise<TrafficControlResponse> =>
  api.get('/api/traffic/control').then(r => r.data);

export default api;
