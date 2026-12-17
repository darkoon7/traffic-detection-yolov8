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
  VideoStreamMessage,
} from '../types';

export const BASE_URL = import.meta.env.VITE_API_URL ?? 'http://localhost:8000';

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
  onFrame: (frame: VideoStreamMessage) => void,
  options: { conf?: number; frameSkip?: number; signal?: AbortSignal } = {}
): Promise<void> => {
  const { conf = 0.25, frameSkip = 2, signal } = options;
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
    throw new Error(await errorText(resp));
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
        onFrame(JSON.parse(trimmed) as VideoStreamMessage);
      } catch {
        // skip malformed line
      }
    }
  }
};

const errorText = async (resp: Response): Promise<string> => {
  try {
    const body = await resp.json();
    return typeof body.detail === 'string' ? body.detail : `Request failed (${resp.status})`;
  } catch {
    return `Request failed (${resp.status})`;
  }
};

/** Turn an axios/fetch error into a short message for the user. */
export const describeError = (err: unknown): string => {
  if (axios.isAxiosError(err)) {
    if (!err.response) return 'Cannot reach the backend. Is it running on ' + BASE_URL + '?';
    const detail = (err.response.data as { detail?: unknown } | undefined)?.detail;
    return typeof detail === 'string' ? detail : `Request failed (${err.response.status})`;
  }
  if (err instanceof Error) {
    return err.message === 'Failed to fetch' ? 'Cannot reach the backend. Is it running on ' + BASE_URL + '?' : err.message;
  }
  return 'Something went wrong.';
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
