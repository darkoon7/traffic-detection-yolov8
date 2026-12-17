import { useCallback, useEffect, useRef, useState, type DragEvent } from 'react';
import { Camera, CameraOff, Film, Image as ImageIcon, Square, Upload } from 'lucide-react';
import { describeError, detectImage, streamVideoDetection } from '../services/api';
import { useWebcam } from '../hooks/useWebcam';
import { useWebSocket } from '../hooks/useWebSocket';
import { useToast } from '../components/Toasts';
import { Card, EmptyState, PageHeader } from '../components/ui';
import { DetectionSummary } from '../components/DetectionSummary';
import type { DetectionResponse, WSVideoFrame } from '../types';

type Mode = 'image' | 'video' | 'live';
const IMAGE_TYPES = '.jpg,.jpeg,.png,.webp,.bmp';
const VIDEO_TYPES = '.mp4,.avi,.mov,.mkv,.webm';

const DropZone = ({ accept, onFile, label }: { accept: string; onFile: (f: File) => void; label: string }) => {
  const input = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    setOver(false);
    const file = e.dataTransfer.files[0];
    if (file) onFile(file);
  };
  return (
    <div
      className={`upload-zone ${over ? 'dragover' : ''}`}
      onClick={() => input.current?.click()}
      onDragOver={e => { e.preventDefault(); setOver(true); }}
      onDragLeave={() => setOver(false)}
      onDrop={onDrop}
      role="button"
      tabIndex={0}
      onKeyDown={e => (e.key === 'Enter' || e.key === ' ') && input.current?.click()}
    >
      <Upload size={28} className="text-accent" />
      <div style={{ marginTop: 12, fontWeight: 600 }}>{label}</div>
      <div className="text-tertiary" style={{ fontSize: 12, marginTop: 4 }}>Drag and drop, or click to choose ({accept.replaceAll(',', ' ')})</div>
      <input
        ref={input}
        type="file"
        accept={accept}
        hidden
        onChange={e => {
          const file = e.target.files?.[0];
          if (file) onFile(file);
          e.target.value = '';
        }}
      />
    </div>
  );
};

const ImageMode = ({ conf }: { conf: number }) => {
  const toast = useToast();
  const [result, setResult] = useState<DetectionResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState(0);

  const run = async (file: File) => {
    setBusy(true);
    setProgress(0);
    try {
      setResult(await detectImage(file, conf, setProgress));
    } catch (err) {
      toast({ type: 'error', title: 'Detection failed', message: describeError(err) });
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="content-grid-2">
      <Card title="Image">
        <div className="stack">
          <DropZone accept={IMAGE_TYPES} onFile={run} label={busy ? 'Detecting…' : 'Upload a traffic image'} />
          {busy && <div className="progress-bar"><div className="progress-bar-fill" style={{ width: `${Math.max(progress, 15)}%` }} /></div>}
          {result?.annotated_image && (
            <div className="detection-container">
              <img src={`data:image/jpeg;base64,${result.annotated_image}`} alt="Detection result" />
            </div>
          )}
        </div>
      </Card>
      <Card title="Result">
        {result ? (
          <DetectionSummary counts={result.counts} total={result.total} confidence={result.confidence}
            inferenceMs={result.inference_ms} density={result.traffic_density} />
        ) : (
          <EmptyState icon={<ImageIcon size={40} />} title="No image yet" sub="Upload an image to count the vehicles in it." />
        )}
      </Card>
    </div>
  );
};

const VideoMode = ({ conf }: { conf: number }) => {
  const toast = useToast();
  const [frame, setFrame] = useState<WSVideoFrame | null>(null);
  const [running, setRunning] = useState(false);
  const [frameSkip, setFrameSkip] = useState(2);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => () => abortRef.current?.abort(), []);

  const run = async (file: File) => {
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    setRunning(true);
    setFrame(null);
    try {
      await streamVideoDetection(file, msg => {
        if (msg.type === 'error') toast({ type: 'error', title: 'Video error', message: msg.message });
        else setFrame(msg);
      }, { conf, frameSkip, signal: controller.signal });
      if (!controller.signal.aborted) toast({ type: 'success', title: 'Video processed' });
    } catch (err) {
      if (!controller.signal.aborted) toast({ type: 'error', title: 'Video failed', message: describeError(err) });
    } finally {
      if (abortRef.current === controller) setRunning(false);
    }
  };

  const stop = () => {
    abortRef.current?.abort();
    setRunning(false);
  };

  return (
    <div className="content-grid-2">
      <Card title="Video" actions={running && <button className="btn btn-danger btn-sm" onClick={stop}><Square size={12} /> Stop</button>}>
        <div className="stack">
          {!running && (
            <>
              <DropZone accept={VIDEO_TYPES} onFile={run} label="Upload a traffic video" />
              <label className="field">
                <span className="label">{frameSkip === 1 ? 'Process every frame' : `Process 1 of every ${frameSkip} frames (faster)`}</span>
                <input type="range" min={1} max={10} value={frameSkip} onChange={e => setFrameSkip(Number(e.target.value))} />
              </label>
            </>
          )}
          {frame && (
            <>
              <div className="detection-container">
                {frame.annotated_frame && <img src={`data:image/jpeg;base64,${frame.annotated_frame}`} alt="Current video frame" />}
              </div>
              <div className="row-between text-secondary" style={{ fontSize: 12 }}>
                <span>Frame {frame.frame_index} / {frame.total_frames || '?'}</span>
                <span>{frame.progress}%</span>
              </div>
              <div className="progress-bar"><div className="progress-bar-fill" style={{ width: `${frame.progress}%` }} /></div>
            </>
          )}
          {running && !frame && <div className="skeleton" style={{ height: 260 }} />}
        </div>
      </Card>
      <Card title="Live result">
        {frame ? (
          <DetectionSummary counts={frame.counts} total={frame.total} confidence={frame.confidence}
            inferenceMs={frame.inference_ms} density={frame.traffic_density} fps={frame.fps} />
        ) : (
          <EmptyState icon={<Film size={40} />} title="No video yet" sub="Results stream in frame by frame while the video is processed." />
        )}
      </Card>
    </div>
  );
};

const LiveMode = ({ conf }: { conf: number }) => {
  const cam = useWebcam();
  const socket = useWebSocket();
  const toast = useToast();
  const { captureBase64 } = cam;
  const { sendFrame } = socket;
  const active = cam.status === 'active';

  useEffect(() => {
    if (socket.error) toast({ type: 'error', title: 'Live detection', message: socket.error });
  }, [socket.error, toast]);

  // Send a new frame whenever the previous one has been answered.
  const pump = useCallback(() => {
    const data = captureBase64();
    if (data) sendFrame(data, conf);
  }, [captureBase64, sendFrame, conf]);

  useEffect(() => {
    if (!active || socket.status !== 'connected') return;
    const id = setInterval(pump, 50);
    return () => clearInterval(id);
  }, [active, socket.status, pump]);

  const start = async () => {
    socket.connect();
    await cam.start();
  };
  const stop = () => {
    cam.stop();
    socket.disconnect();
  };

  const d = socket.lastDetection;
  return (
    <div className="content-grid-2">
      <Card
        title="Webcam"
        actions={active
          ? <button className="btn btn-danger btn-sm" onClick={stop}><CameraOff size={12} /> Stop</button>
          : <button className="btn btn-primary btn-sm" onClick={start} disabled={cam.status === 'requesting'}><Camera size={12} /> Start camera</button>}
      >
        <div className="stack">
          <div className="detection-container" style={{ display: active ? 'block' : 'none' }}>
            {/* The raw camera feed stays hidden once annotated frames arrive. */}
            <video ref={cam.videoRef} muted playsInline style={{ display: d?.annotated_frame ? 'none' : 'block' }} />
            {d?.annotated_frame && <img src={`data:image/jpeg;base64,${d.annotated_frame}`} alt="Live detection" />}
          </div>
          {!active && (
            <EmptyState icon={<Camera size={40} />} title={cam.errorMessage ? 'Camera unavailable' : 'Camera off'}
              sub={cam.errorMessage ?? 'Start the camera to detect vehicles in real time.'} />
          )}
          <div className="row text-secondary" style={{ fontSize: 12 }}>
            <span className={`status-dot ${socket.status === 'connected' ? 'online' : socket.status === 'error' ? 'offline' : 'idle'}`} />
            Server connection: {socket.status}
          </div>
        </div>
      </Card>
      <Card title="Live result">
        {d ? (
          <DetectionSummary counts={d.counts} total={d.total} confidence={d.confidence}
            inferenceMs={d.inference_ms} density={d.traffic_density} fps={d.fps} />
        ) : (
          <EmptyState icon={<Camera size={40} />} title="Waiting for frames" sub="Results appear here as soon as the camera is running." />
        )}
      </Card>
    </div>
  );
};

export const DetectPage = () => {
  const [mode, setMode] = useState<Mode>('image');
  const [conf, setConf] = useState(0.25);
  return (
    <div className="page-wrapper">
      <PageHeader title="Detection" subtitle="Count vehicles in an image, a video, or a live camera." />
      <div className="row-between wrap" style={{ marginBottom: 20, gap: 16 }}>
        <div className="tabs" role="tablist" style={{ minWidth: 360 }}>
          {([['image', 'Image'], ['video', 'Video'], ['live', 'Live camera']] as const).map(([key, label]) => (
            <button key={key} role="tab" aria-selected={mode === key} className={`tab ${mode === key ? 'active' : ''}`} onClick={() => setMode(key)}>
              {label}
            </button>
          ))}
        </div>
        <label className="field row" style={{ gap: 12 }}>
          <span className="label">Confidence ≥ {Math.round(conf * 100)}%</span>
          <input type="range" min={0.05} max={0.95} step={0.05} value={conf} onChange={e => setConf(Number(e.target.value))} />
        </label>
      </div>
      {mode === 'image' && <ImageMode conf={conf} />}
      {mode === 'video' && <VideoMode conf={conf} />}
      {mode === 'live' && <LiveMode conf={conf} />}
    </div>
  );
};
