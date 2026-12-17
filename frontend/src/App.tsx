import { lazy, Suspense, useState } from 'react';
import { BrowserRouter, NavLink, Navigate, Route, Routes, useLocation } from 'react-router-dom';
import { BarChart3, ChevronsLeft, ChevronsRight, LayoutDashboard, ScanSearch, Server, TrafficCone } from 'lucide-react';
import { fetchHealth } from './services/api';
import { usePolling } from './hooks/usePolling';
import { ToastProvider } from './components/Toasts';

// Pages load on demand so the first screen appears faster.
const DashboardPage = lazy(() => import('./pages/Dashboard').then(m => ({ default: m.DashboardPage })));
const DetectPage = lazy(() => import('./pages/Detect').then(m => ({ default: m.DetectPage })));
const IntersectionPage = lazy(() => import('./pages/IntersectionPage').then(m => ({ default: m.IntersectionPage })));
const AnalyticsPage = lazy(() => import('./pages/Analytics').then(m => ({ default: m.AnalyticsPage })));
const SystemPage = lazy(() => import('./pages/System').then(m => ({ default: m.SystemPage })));

const NAV = [
  { to: '/', label: 'Overview', icon: LayoutDashboard },
  { to: '/detect', label: 'Detection', icon: ScanSearch },
  { to: '/intersection', label: 'Intersection', icon: TrafficCone },
  { to: '/analytics', label: 'Analytics', icon: BarChart3 },
  { to: '/system', label: 'System', icon: Server },
];

const Layout = () => {
  const [collapsed, setCollapsed] = useState(false);
  const health = usePolling(fetchHealth, 5000);
  const location = useLocation();
  const h = health.data;
  const backendUp = !!h && !health.error;
  const page = NAV.find(n => (n.to === '/' ? location.pathname === '/' : location.pathname.startsWith(n.to)))?.label ?? '';

  return (
    <div className="app-layout">
      <div className="grid-bg" />
      <aside className={`sidebar ${collapsed ? 'collapsed' : ''}`}>
        <div className="sidebar-logo">
          <TrafficCone size={26} color="var(--accent-green)" style={{ flexShrink: 0 }} />
          <div className="sidebar-logo-text">TRAFF<span>IQ</span></div>
        </div>
        <nav className="sidebar-nav">
          {NAV.map(({ to, label, icon: Icon }) => (
            <NavLink key={to} to={to} end={to === '/'} className={({ isActive }) => `nav-item ${isActive ? 'active' : ''}`} title={label}>
              <Icon size={18} className="nav-icon" />
              <span className="nav-label">{label}</span>
            </NavLink>
          ))}
        </nav>
        <div className="sidebar-footer">
          <div className="sidebar-status-item">
            <span className={`status-dot ${backendUp ? 'online' : 'offline'}`} />
            <div className="sidebar-status-text">
              <span className="sidebar-status-label">Backend</span>
              <span className="sidebar-status-value">{backendUp ? 'Connected' : 'Offline'}</span>
            </div>
          </div>
          <div className="sidebar-status-item">
            <span className={`status-dot ${h?.model_loaded ? 'online' : h ? 'warning' : 'idle'}`} />
            <div className="sidebar-status-text">
              <span className="sidebar-status-label">Model · {h?.device === 'cpu' ? 'CPU' : h ? 'GPU' : '—'}</span>
              <span className="sidebar-status-value">{h ? (h.model_loaded ? h.model_path.split(/[\\/]/).pop() : 'Not loaded') : '—'}</span>
            </div>
          </div>
          <button className="nav-item collapse-btn" onClick={() => setCollapsed(c => !c)} aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}>
            {collapsed ? <ChevronsRight size={18} className="nav-icon" /> : <ChevronsLeft size={18} className="nav-icon" />}
            <span className="nav-label">Collapse</span>
          </button>
        </div>
      </aside>
      <main className={`main-content ${collapsed ? 'sidebar-collapsed' : ''}`}>
        <header className="topbar">
          <div className="topbar-title">TRAFFIQ / <span>{page}</span></div>
          <div className="topbar-right">
            <div className="topbar-status">
              <span className={`status-dot ${backendUp ? 'online' : 'offline'}`} />
              {backendUp ? (h?.cuda_device_name ?? 'CPU inference') : 'Backend offline'}
            </div>
          </div>
        </header>
        {!backendUp && !health.loading && (
          <div className="offline-banner">
            Can't reach the backend. Start it with <code>cd backend</code> then <code>uvicorn main:app --reload</code>.
          </div>
        )}
        <Suspense fallback={<div className="page-wrapper"><div className="skeleton" style={{ height: 320 }} /></div>}>
        <Routes>
          <Route path="/" element={<DashboardPage />} />
          <Route path="/detect" element={<DetectPage />} />
          <Route path="/intersection" element={<IntersectionPage />} />
          <Route path="/analytics" element={<AnalyticsPage />} />
          <Route path="/system" element={<SystemPage />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
        </Suspense>
      </main>
    </div>
  );
};

export const App = () => (
  <BrowserRouter>
    <ToastProvider>
      <Layout />
    </ToastProvider>
  </BrowserRouter>
);
