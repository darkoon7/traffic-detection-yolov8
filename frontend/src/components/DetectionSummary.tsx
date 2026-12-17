import type { TrafficDensity } from '../types';
import { DensityBadge } from './ui';

export const CLASS_COLORS: Record<string, string> = {
  car: '#00d4ff',
  bus: '#f59e0b',
  truck: '#a78bfa',
  motorbike: '#00ff88',
  bicycle: '#f472b6',
};

interface Props {
  counts: Record<string, number>;
  total: number;
  confidence: number;
  inferenceMs: number;
  density: TrafficDensity;
  fps?: number;
}

/** Vehicle count, density and per-class bars for one detection result. */
export const DetectionSummary = ({ counts, total, confidence, inferenceMs, density, fps }: Props) => {
  const max = Math.max(1, ...Object.values(counts));
  return (
    <div className="stack">
      <div className="summary-grid">
        <div>
          <div className="label">Vehicles</div>
          <div className="summary-value">{total}</div>
        </div>
        <div>
          <div className="label">Density</div>
          <div style={{ marginTop: 6 }}><DensityBadge density={density} /></div>
        </div>
        <div>
          <div className="label">Avg confidence</div>
          <div className="summary-value">{total || Object.values(counts).some(Boolean) ? `${Math.round(confidence * 100)}%` : '—'}</div>
        </div>
        <div>
          <div className="label">{fps !== undefined ? 'FPS' : 'Inference'}</div>
          <div className="summary-value">{fps !== undefined ? fps.toFixed(1) : `${Math.round(inferenceMs)}ms`}</div>
        </div>
      </div>
      <div className="stack-sm">
        {Object.entries(counts).map(([cls, n]) => (
          <div key={cls} className="class-row">
            <span className="class-name">{cls}</span>
            <div className="class-bar">
              <div style={{ width: `${(n / max) * 100}%`, background: CLASS_COLORS[cls] ?? 'var(--accent-green)' }} />
            </div>
            <span className="text-mono class-count">{n}</span>
          </div>
        ))}
      </div>
      <p className="hint">Bicycles are shown but don't count toward traffic density.</p>
    </div>
  );
};
