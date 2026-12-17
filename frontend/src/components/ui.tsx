import type { ReactNode } from 'react';
import type { LightState, TrafficDensity } from '../types';

export const PageHeader = ({ title, subtitle, actions }: { title: string; subtitle?: string; actions?: ReactNode }) => (
  <div className="page-header row-between">
    <div>
      <h1 className="page-title">{title}</h1>
      {subtitle && <p className="page-subtitle">{subtitle}</p>}
    </div>
    {actions && <div className="row">{actions}</div>}
  </div>
);

export const StatCard = ({ label, value, sub, icon }: { label: string; value: ReactNode; sub?: ReactNode; icon?: ReactNode }) => (
  <div className="stat-card">
    <div className="row-between">
      <div className="stat-label">{label}</div>
      {icon && <span className="text-tertiary">{icon}</span>}
    </div>
    <div className="stat-value">{value}</div>
    {sub && <div className="stat-sub">{sub}</div>}
  </div>
);

export const DensityBadge = ({ density }: { density: TrafficDensity | string }) => (
  <span className={`badge badge-${density}`}>{density}</span>
);

export const TrafficLight = ({ state, compact = false }: { state: LightState | string; compact?: boolean }) => (
  <div className={`traffic-light ${compact ? 'traffic-light-sm' : ''}`} role="img" aria-label={`Light ${state}`}>
    {(['RED', 'YELLOW', 'GREEN'] as const).map(color => (
      <div key={color} className={`traffic-bulb ${state === color ? `active-${color.toLowerCase()}` : 'inactive'}`} />
    ))}
  </div>
);

export const EmptyState = ({ icon, title, sub }: { icon: ReactNode; title: string; sub?: ReactNode }) => (
  <div className="empty-state">
    <div className="empty-state-icon">{icon}</div>
    <div className="empty-state-title">{title}</div>
    {sub && <div className="empty-state-sub">{sub}</div>}
  </div>
);

export const Card = ({ title, actions, children, className = '' }: { title?: ReactNode; actions?: ReactNode; children: ReactNode; className?: string }) => (
  <section className={`card static ${className}`}>
    {(title || actions) && (
      <div className="card-head">
        {title && <h2 className="label">{title}</h2>}
        {actions}
      </div>
    )}
    {children}
  </section>
);

export const formatTime = (iso: string) =>
  new Date(iso).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
