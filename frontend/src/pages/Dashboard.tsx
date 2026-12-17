import { Link } from 'react-router-dom';
import { Activity, Car, Gauge, ScanSearch, Timer } from 'lucide-react';
import { Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { fetchAnalytics, fetchTrafficControl } from '../services/api';
import { usePolling } from '../hooks/usePolling';
import { Card, EmptyState, PageHeader, StatCard, formatTime } from '../components/ui';
import { IntersectionView } from '../components/Intersection';
import { CLASS_COLORS } from '../components/DetectionSummary';
import { CHART_AXIS, CHART_GRID, CHART_TOOLTIP } from './chartTheme';

export const DashboardPage = () => {
  const analytics = usePolling(fetchAnalytics, 3000);
  const traffic = usePolling(fetchTrafficControl, 1000);
  const a = analytics.data;
  const series = a?.vehicle_over_time.map(p => ({ time: formatTime(p.timestamp), value: p.value })) ?? [];

  return (
    <div className="page-wrapper">
      <PageHeader
        title="Overview"
        subtitle="Live traffic detection and adaptive signal control."
        actions={<Link to="/detect" className="btn btn-primary"><ScanSearch size={14} /> Start detecting</Link>}
      />
      <div className="stat-grid" style={{ marginBottom: 20 }}>
        <StatCard label="Detections" value={a?.total_detections ?? '—'} sub="images, video and live frames" icon={<Activity size={16} />} />
        <StatCard label="Peak vehicles" value={a?.peak_vehicles ?? '—'} sub="in one frame" icon={<Car size={16} />} />
        <StatCard label="Avg confidence" value={a ? `${Math.round(a.avg_confidence)}%` : '—'} sub="mean detection confidence" icon={<Gauge size={16} />} />
        <StatCard label="Avg inference" value={a ? `${Math.round(a.avg_inference_ms)}ms` : '—'} sub={a?.avg_fps ? `${a.avg_fps} FPS live` : 'per frame'} icon={<Timer size={16} />} />
      </div>
      <div className="content-grid-2">
        <Card title="Vehicles over time">
          {series.length ? (
            <ResponsiveContainer width="100%" height={260}>
              <AreaChart data={series}>
                <defs>
                  <linearGradient id="veh" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor="#00ff88" stopOpacity={0.35} />
                    <stop offset="100%" stopColor="#00ff88" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid {...CHART_GRID} />
                <XAxis dataKey="time" {...CHART_AXIS} minTickGap={40} />
                <YAxis {...CHART_AXIS} allowDecimals={false} width={32} />
                <Tooltip {...CHART_TOOLTIP} />
                <Area type="monotone" dataKey="value" name="Vehicles" stroke="#00ff88" fill="url(#veh)" strokeWidth={2} isAnimationActive={false} />
              </AreaChart>
            </ResponsiveContainer>
          ) : (
            <EmptyState icon={<Activity size={40} />} title="No data yet" sub="Run a detection and the vehicle count will show up here." />
          )}
          {!!a?.class_distribution.length && (
            <div className="legend-row">
              {a.class_distribution.map(c => (
                <span key={c.cls} className="legend-item">
                  <span className="legend-dot" style={{ background: CLASS_COLORS[c.cls] }} />
                  {c.cls} <b className="text-mono">{c.count}</b>
                </span>
              ))}
            </div>
          )}
        </Card>
        <Card title="Intersection" actions={<Link to="/intersection" className="btn btn-ghost btn-sm">Open</Link>}>
          <IntersectionView data={traffic.data} />
          {traffic.data && <p className="hint" style={{ marginTop: 12 }}>{traffic.data.ai_decision}</p>}
        </Card>
      </div>
    </div>
  );
};
