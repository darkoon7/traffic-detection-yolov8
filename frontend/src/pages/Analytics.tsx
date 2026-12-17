import { BarChart3, RefreshCw } from 'lucide-react';
import { Bar, BarChart, CartesianGrid, Cell, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { fetchAnalytics, fetchHistory } from '../services/api';
import { usePolling } from '../hooks/usePolling';
import { Card, DensityBadge, EmptyState, PageHeader, StatCard, formatTime } from '../components/ui';
import { CLASS_COLORS } from '../components/DetectionSummary';
import { CHART_AXIS, CHART_GRID, CHART_TOOLTIP } from './chartTheme';
import type { TimeSeriesPoint } from '../types';

const toSeries = (points: TimeSeriesPoint[]) => points.map(p => ({ time: formatTime(p.timestamp), value: p.value }));

const LineCard = ({ title, data, color, unit }: { title: string; data: TimeSeriesPoint[]; color: string; unit?: string }) => (
  <Card title={title}>
    {data.length ? (
      <ResponsiveContainer width="100%" height={200}>
        <LineChart data={toSeries(data)}>
          <CartesianGrid {...CHART_GRID} />
          <XAxis dataKey="time" {...CHART_AXIS} minTickGap={40} />
          <YAxis {...CHART_AXIS} width={36} unit={unit} allowDecimals={!!unit} />
          <Tooltip {...CHART_TOOLTIP} />
          <Line type="monotone" dataKey="value" name={title} stroke={color} strokeWidth={2} dot={false} isAnimationActive={false} />
        </LineChart>
      </ResponsiveContainer>
    ) : <EmptyState icon={<BarChart3 size={32} />} title="No data yet" />}
  </Card>
);

export const AnalyticsPage = () => {
  const analytics = usePolling(fetchAnalytics, 5000);
  const history = usePolling(() => fetchHistory(50), 5000);
  const a = analytics.data;
  const refresh = () => { analytics.refresh(); history.refresh(); };

  return (
    <div className="page-wrapper">
      <PageHeader
        title="Analytics"
        subtitle="Everything detected since the backend started (kept in memory)."
        actions={<button className="btn btn-ghost btn-sm" onClick={refresh}><RefreshCw size={12} /> Refresh</button>}
      />
      <div className="stat-grid" style={{ marginBottom: 20 }}>
        <StatCard label="Detections" value={a?.total_detections ?? '—'} />
        <StatCard label="Peak vehicles" value={a?.peak_vehicles ?? '—'} />
        <StatCard label="Avg confidence" value={a ? `${Math.round(a.avg_confidence)}%` : '—'} />
        <StatCard label="Avg FPS (live)" value={a ? (a.avg_fps || '—') : '—'} />
      </div>
      <div className="content-grid-2" style={{ marginBottom: 20 }}>
        <LineCard title="Vehicles per frame" data={a?.vehicle_over_time ?? []} color="#00ff88" />
        <Card title="Vehicle types">
          {a?.class_distribution.length ? (
            <ResponsiveContainer width="100%" height={200}>
              <BarChart data={a.class_distribution}>
                <CartesianGrid {...CHART_GRID} />
                <XAxis dataKey="cls" {...CHART_AXIS} />
                <YAxis {...CHART_AXIS} width={36} allowDecimals={false} />
                <Tooltip {...CHART_TOOLTIP} cursor={{ fill: 'rgba(255,255,255,0.04)' }} />
                <Bar dataKey="count" name="Detected" radius={[4, 4, 0, 0]} isAnimationActive={false}>
                  {a.class_distribution.map(c => <Cell key={c.cls} fill={CLASS_COLORS[c.cls] ?? '#00ff88'} />)}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          ) : <EmptyState icon={<BarChart3 size={32} />} title="No data yet" />}
        </Card>
        <LineCard title="Confidence" data={a?.confidence_over_time ?? []} color="#00d4ff" unit="%" />
        <LineCard title="FPS (video & live)" data={a?.fps_over_time ?? []} color="#a78bfa" />
      </div>
      <Card title={`Recent detections${history.data ? ` (${history.data.total_count} total)` : ''}`}>
        {history.data?.entries.length ? (
          <div className="table-scroll">
            <table className="table">
              <thead><tr><th>Time</th><th>Source</th><th>Vehicles</th><th>By type</th><th>Density</th><th>Confidence</th><th>Inference</th></tr></thead>
              <tbody>
                {history.data.entries.map(e => (
                  <tr key={e.id}>
                    <td className="text-mono">{formatTime(e.timestamp)}</td>
                    <td>{e.source}</td>
                    <td className="text-mono">{e.total}</td>
                    <td className="text-secondary">{Object.entries(e.counts).filter(([, n]) => n).map(([c, n]) => `${n} ${c}`).join(', ') || '—'}</td>
                    <td><DensityBadge density={e.traffic_density} /></td>
                    <td className="text-mono">{Object.values(e.counts).some(Boolean) ? `${Math.round(e.confidence * 100)}%` : '—'}</td>
                    <td className="text-mono">{Math.round(e.inference_ms)}ms</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : <EmptyState icon={<BarChart3 size={32} />} title="No detections yet" sub="Detections from every page are listed here." />}
      </Card>
    </div>
  );
};
