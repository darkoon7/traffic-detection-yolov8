// TRAFFIQ TypeScript type definitions

export interface BBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface Detection {
  cls: string;
  confidence: number;
  bbox: BBox;
}

export type TrafficDensity = 'LOW' | 'MODERATE' | 'HIGH' | 'CRITICAL';
export type LightState = 'GREEN' | 'YELLOW' | 'RED';

export interface DetectionResponse {
  detections: Detection[];
  counts: Record<string, number>;
  total: number;
  confidence: number;
  inference_ms: number;
  fps?: number;
  traffic_density: TrafficDensity;
  annotated_image?: string;
  timestamp: string;
}

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  model_path: string;
  device: string;
  cuda_available: boolean;
  cuda_device_name?: string;
  timestamp: string;
}

export interface ModelInfoResponse {
  name: string;
  model_type: 'traffiq' | 'general' | 'custom';
  framework: string;
  backend: string;
  classes: string[];
  num_classes: number;
  model_path: string;
  model_size_mb: number;
  device: string;
  precision: number | null;
  recall: number | null;
  map50: number | null;
  map50_95: number | null;
  parameters: number | null;
  gflops: number | null;
  status: string;
  load_error?: string | null;
}

export interface SystemInfoResponse {
  gpu_name?: string;
  gpu_available: boolean;
  vram_total_mb?: number;
  vram_used_mb?: number;
  cuda_version?: string;
  torch_version: string;
  ultralytics_version: string;
  python_version: string;
  device: string;
  model_loaded: boolean;
  uptime_seconds: number;
}

export interface HistoryEntry {
  id: string;
  source: string;
  counts: Record<string, number>;
  total: number;
  confidence: number;
  traffic_density: TrafficDensity;
  inference_ms: number;
  fps?: number | null;
  timestamp: string;
}

export interface TimeSeriesPoint {
  timestamp: string;
  value: number;
}

export interface ClassDistributionItem {
  cls: string;
  count: number;
  percentage: number;
}

export interface AnalyticsResponse {
  vehicle_over_time: TimeSeriesPoint[];
  density_over_time: TimeSeriesPoint[];
  confidence_over_time: TimeSeriesPoint[];
  fps_over_time: TimeSeriesPoint[];
  class_distribution: ClassDistributionItem[];
  total_detections: number;
  avg_confidence: number;
  avg_fps: number;
  avg_inference_ms: number;
  peak_vehicles: number;
}

export interface CameraStatus {
  id: string;
  name: string;
  location: string;
  source: string;
  online: boolean;
  fps?: number;
  vehicle_count?: number;
  traffic_density?: TrafficDensity;
  is_demo: boolean;
}

export interface TrafficDirection {
  direction: 'NORTH' | 'SOUTH' | 'EAST' | 'WEST';
  vehicle_count: number;
  traffic_density: TrafficDensity;
  light_state: LightState;
  timer_remaining: number;
  priority: boolean;
}

export interface TrafficControlResponse {
  directions: TrafficDirection[];
  active_phase: string;
  ai_decision: string;
  cycle_count: number;
  last_updated: string;
}

// WebSocket message types
export interface WSFrameMessage {
  type: 'frame';
  data: string; // base64
  conf?: number;
}

export interface WSDetectionMessage {
  type: 'detection';
  detections: Detection[];
  counts: Record<string, number>;
  total: number;
  confidence: number;
  inference_ms: number;
  fps: number;
  traffic_density: TrafficDensity;
  annotated_frame?: string;
}

export interface WSVideoFrame extends WSDetectionMessage {
  frame_index: number;
  total_frames: number;
  progress: number;
  annotated_frame?: string;
}

export type WSMessage = WSDetectionMessage | { type: 'error'; message: string } | { type: 'ping' };

export type VideoStreamMessage = WSVideoFrame | { type: 'error'; message: string };

// UI state
export interface Toast {
  id: string;
  type: 'error' | 'success' | 'warn';
  title: string;
  message?: string;
}
