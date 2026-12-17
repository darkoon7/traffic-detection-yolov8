import { TrafficCone } from 'lucide-react';
import { fetchTrafficControl } from '../services/api';
import { usePolling } from '../hooks/usePolling';
import { Card, DensityBadge, EmptyState, PageHeader } from '../components/ui';
import { IntersectionView } from '../components/Intersection';

export const IntersectionPage = () => {
  const { data, error } = usePolling(fetchTrafficControl, 1000);
  return (
    <div className="page-wrapper">
      <PageHeader title="Intersection control" subtitle="Adaptive signal timing for a 4-way intersection, driven by the latest detections." />
      <div className="content-grid-2">
        <Card title="Live signals">
          {data || !error ? <IntersectionView data={data} /> : (
            <EmptyState icon={<TrafficCone size={40} />} title="Backend unreachable" sub="Start the backend to see the signal state." />
          )}
        </Card>
        <div className="stack">
          <Card title="Controller decision">
            <p style={{ fontSize: 14, lineHeight: 1.6 }}>{data?.ai_decision ?? '…'}</p>
            <div className="row text-secondary" style={{ marginTop: 12, fontSize: 12, gap: 16 }}>
              <span>Active: <b className="text-primary">{data?.active_phase ?? '—'}</b></span>
              <span>Cycles: <b className="text-primary text-mono">{data?.cycle_count ?? 0}</b></span>
            </div>
          </Card>
          <Card title="Directions">
            <table className="table">
              <thead><tr><th>Direction</th><th>Light</th><th>Vehicles</th><th>Density</th><th>Timer</th></tr></thead>
              <tbody>
                {data?.directions.map(d => (
                  <tr key={d.direction}>
                    <td>{d.direction}</td>
                    <td><span className={`light-pill light-${d.light_state}`}>{d.light_state}</span></td>
                    <td className="text-mono">{d.vehicle_count}</td>
                    <td><DensityBadge density={d.traffic_density} /></td>
                    <td className="text-mono">{d.priority ? `${d.timer_remaining}s` : '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Card>
          <Card title="How it works">
            <ul className="hint-list">
              <li>North/South and East/West take turns. The busier pair can keep green for at most two cycles in a row.</li>
              <li>Green time follows density: LOW 15s, MODERATE 25s, HIGH 40s, CRITICAL 55s.</li>
              <li>Each change goes GREEN → YELLOW (3s) → ALL RED (2s).</li>
              <li>The vehicle count from the latest detection is shared across the four approaches (one camera).</li>
            </ul>
          </Card>
        </div>
      </div>
    </div>
  );
};
