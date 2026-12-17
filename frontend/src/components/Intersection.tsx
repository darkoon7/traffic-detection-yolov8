import type { TrafficControlResponse, TrafficDirection } from '../types';
import { TrafficLight } from './ui';

const Approach = ({ d, area }: { d?: TrafficDirection; area: string }) => (
  <div className={`approach approach-${area} ${d?.priority ? 'approach-active' : ''}`}>
    {d && (
      <>
        <TrafficLight state={d.light_state} compact />
        <div className="approach-info">
          <div className="label">{d.direction}</div>
          <div className="text-mono approach-count">{d.vehicle_count}</div>
          <div className="text-secondary approach-sub">
            {d.priority && d.timer_remaining > 0 ? `${d.timer_remaining}s` : 'vehicles'}
          </div>
        </div>
      </>
    )}
  </div>
);

/** 4-way intersection diagram driven by /api/traffic/control. */
export const IntersectionView = ({ data }: { data: TrafficControlResponse | null }) => {
  const by = (name: string) => data?.directions.find(d => d.direction === name);
  return (
    <div className="intersection">
      <div />
      <Approach d={by('NORTH')} area="n" />
      <div />
      <Approach d={by('WEST')} area="w" />
      <div className="road-center">
        <div className="center-label">
          <div className="label">Active</div>
          <div className="text-mono" style={{ fontSize: 12, marginTop: 4 }}>{data?.active_phase ?? '—'}</div>
        </div>
      </div>
      <Approach d={by('EAST')} area="e" />
      <div />
      <Approach d={by('SOUTH')} area="s" />
      <div />
    </div>
  );
};
