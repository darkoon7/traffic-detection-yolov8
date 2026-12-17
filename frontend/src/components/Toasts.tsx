import { createContext, useCallback, useContext, useState, type ReactNode } from 'react';
import { AlertTriangle, CheckCircle2, X, XCircle } from 'lucide-react';
import type { Toast } from '../types';

type Push = (toast: Omit<Toast, 'id'>) => void;
const ToastContext = createContext<Push>(() => {});

export const useToast = () => useContext(ToastContext);

const ICONS = { error: XCircle, success: CheckCircle2, warn: AlertTriangle };
const COLORS = { error: 'var(--accent-red)', success: 'var(--accent-green)', warn: 'var(--accent-amber)' };

export const ToastProvider = ({ children }: { children: ReactNode }) => {
  const [toasts, setToasts] = useState<Toast[]>([]);

  const dismiss = useCallback((id: string) => setToasts(t => t.filter(x => x.id !== id)), []);
  const push = useCallback<Push>(toast => {
    const id = Math.random().toString(36).slice(2);
    setToasts(t => [...t.slice(-3), { ...toast, id }]);
    setTimeout(() => dismiss(id), toast.type === 'error' ? 7000 : 4000);
  }, [dismiss]);

  return (
    <ToastContext.Provider value={push}>
      {children}
      <div className="toast-container" role="status" aria-live="polite">
        {toasts.map(t => {
          const Icon = ICONS[t.type];
          return (
            <div key={t.id} className={`toast toast-${t.type}`}>
              <Icon size={18} color={COLORS[t.type]} style={{ flexShrink: 0, marginTop: 1 }} />
              <div style={{ flex: 1 }}>
                <div style={{ fontWeight: 600, fontSize: 13 }}>{t.title}</div>
                {t.message && <div className="text-secondary" style={{ fontSize: 12, marginTop: 2 }}>{t.message}</div>}
              </div>
              <button className="icon-btn" onClick={() => dismiss(t.id)} aria-label="Dismiss"><X size={14} /></button>
            </div>
          );
        })}
      </div>
    </ToastContext.Provider>
  );
};
