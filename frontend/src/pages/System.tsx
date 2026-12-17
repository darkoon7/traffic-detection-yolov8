import { useState, type FormEvent } from 'react';
import { AlertTriangle, Cpu, Plus, Trash2, Video } from 'lucide-react';
import { addCamera, describeError, fetchCameras, fetchModelInfo, fetchSystemInfo, removeCamera } from '../services/api';
import { usePolling } from '../hooks/usePolling';
import { useToast } from '../components/Toasts';
import { Card, EmptyState, PageHeader } from '../components/ui';

const Row = ({ k, v }: { k: string; v: React.ReactNode }) => (
  <div className="kv"><span className="text-secondary">{k}</span><span className="text-mono">{v ?? '—'}</span></div>
);
const pct = (v: number | null) => (v === null ? '—' : `${v.toFixed(1)}%`);

export const SystemPage = () => {
  const toast = useToast();
  const model = usePolling(fetchModelInfo, 15000);
  const system = usePolling(fetchSystemInfo, 5000);
  const cameras = usePolling(fetchCameras, 10000);
  const [form, setForm] = useState({ name: '', location: '', source: '0' });

  const m = model.data;
  const s = system.data;

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    try {
      await addCamera(form);
      setForm({ name: '', location: '', source: '0' });
      cameras.refresh();
      toast({ type: 'success', title: 'Camera added' });
    } catch (err) {
      toast({ type: 'error', title: 'Could not add camera', message: describeError(err) });
    }
  };

  const remove = async (id: string) => {
    try {
      await removeCamera(id);
      cameras.refresh();
    } catch (err) {
      toast({ type: 'error', title: 'Could not remove camera', message: describeError(err) });
    }
  };

  return (
    <div className="page-wrapper">
      <PageHeader title="System" subtitle="Model, hardware and camera configuration." />
      <div className="content-grid-2" style={{ marginBottom: 20 }}>
        <Card title="Model" actions={m && <span className={`badge ${m.status === 'READY' ? 'badge-green' : 'badge-red'}`}>{m.status}</span>}>
          {m ? (
            <div className="stack">
              <Row k="Model" v={m.name} />
              <Row k="Classes" v={m.classes.join(', ') || '—'} />
              <Row k="Device" v={m.device} />
              <Row k="Size" v={`${m.model_size_mb} MB`} />
              <Row k="Parameters" v={m.parameters ? `${(m.parameters / 1e6).toFixed(1)}M` : null} />
              <Row k="GFLOPs" v={m.gflops} />
              {m.load_error && <div className="notice notice-red"><AlertTriangle size={14} /> {m.load_error}</div>}
              {m.model_type !== 'general' ? (
                <>
                  <Row k="Validation mAP50" v={pct(m.map50)} />
                  <Row k="Validation mAP50-95" v={pct(m.map50_95)} />
                  <Row k="Precision / Recall" v={`${pct(m.precision)} / ${pct(m.recall)}`} />
                  {m.model_type === 'traffiq' && (
                    <p className="hint">Trained on COCO street photos and VisDrone traffic footage. Scores are measured on 1,425 held-out images from both.</p>
                  )}
                  {m.model_type === 'custom' && <div className="notice notice-amber">
                    <AlertTriangle size={14} />
                    <span>This model was trained on a single CCTV camera. These scores are measured on that same camera and drop sharply on other scenes. Set <code>MODEL=auto</code> in <code>backend/.env</code> for any-camera use.</span>
                  </div>}
                </>
              ) : (
                <p className="hint">General pretrained model: works on any camera and detects trucks. Run <code>train_more_data.bat</code> to train a TRAFFIQ model; it becomes the default automatically.</p>
              )}
            </div>
          ) : <EmptyState icon={<Cpu size={32} />} title={model.error ? 'Backend unreachable' : 'Loading…'} />}
        </Card>
        <Card title="Hardware">
          {s ? (
            <div className="stack">
              <Row k="GPU" v={s.gpu_available ? s.gpu_name : 'None (running on CPU)'} />
              <Row k="VRAM" v={s.vram_total_mb ? `${s.vram_used_mb ?? 0} / ${s.vram_total_mb} MB` : null} />
              <Row k="CUDA" v={s.cuda_version} />
              <Row k="PyTorch" v={s.torch_version} />
              <Row k="Ultralytics" v={s.ultralytics_version} />
              <Row k="Python" v={s.python_version.split(' ')[0]} />
              <Row k="Uptime" v={`${Math.floor(s.uptime_seconds / 60)} min`} />
            </div>
          ) : <EmptyState icon={<Cpu size={32} />} title={system.error ? 'Backend unreachable' : 'Loading…'} />}
        </Card>
      </div>
      <Card title="Cameras">
        <form className="camera-form" onSubmit={submit}>
          <input className="input" placeholder="Name" required value={form.name} onChange={e => setForm({ ...form, name: e.target.value })} />
          <input className="input" placeholder="Location" required value={form.location} onChange={e => setForm({ ...form, location: e.target.value })} />
          <input className="input" placeholder="Source (0, RTSP URL, file)" required value={form.source} onChange={e => setForm({ ...form, source: e.target.value })} />
          <button className="btn btn-primary" type="submit"><Plus size={14} /> Add</button>
        </form>
        {cameras.data?.cameras.length ? (
          <table className="table" style={{ marginTop: 16 }}>
            <thead><tr><th>ID</th><th>Name</th><th>Location</th><th>Source</th><th /></tr></thead>
            <tbody>
              {cameras.data.cameras.map(c => (
                <tr key={c.id}>
                  <td className="text-mono">{c.id}</td>
                  <td>{c.name}</td>
                  <td>{c.location}</td>
                  <td className="text-mono">{c.source}</td>
                  <td style={{ textAlign: 'right' }}>
                    <button className="btn btn-ghost btn-sm" onClick={() => remove(c.id)} aria-label={`Remove ${c.name}`}><Trash2 size={12} /></button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : <EmptyState icon={<Video size={32} />} title="No cameras" sub="Register camera sources here (stored in memory until the backend restarts)." />}
      </Card>
    </div>
  );
};
