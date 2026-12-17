const CONFIG = {
  normal:    { label: 'Normal',    dot: '#10B981', bg: 'rgba(16,185,129,0.12)',  border: 'rgba(16,185,129,0.25)',  text: '#10B981' },
  pneumonia: { label: 'Pneumonia', dot: '#F87171', bg: 'rgba(248,113,113,0.12)', border: 'rgba(248,113,113,0.25)', text: '#F87171' },
  warning:   { label: 'Warning',   dot: '#FB923C', bg: 'rgba(251,146,60,0.12)',  border: 'rgba(251,146,60,0.25)',  text: '#FB923C' },
  critical:  { label: 'Critical',  dot: '#F87171', bg: 'rgba(248,113,113,0.18)', border: 'rgba(248,113,113,0.35)', text: '#F87171' },
  pending:   { label: 'Pending',   dot: '#6B7280', bg: 'var(--surface)',          border: 'var(--border)',          text: 'var(--text-3)' },
};

export default function StatusBadge({ status }) {
  const cfg = CONFIG[(status || 'pending').toLowerCase()] || CONFIG.pending;
  return (
    <span
      className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] font-semibold border"
      style={{ background: cfg.bg, borderColor: cfg.border, color: cfg.text }}
    >
      <span className="w-1.5 h-1.5 rounded-full flex-shrink-0" style={{ background: cfg.dot }} />
      {cfg.label}
    </span>
  );
}
