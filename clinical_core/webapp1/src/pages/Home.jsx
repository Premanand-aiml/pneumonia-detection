import { MODEL_METRICS, DISEASE_LABELS, DISEASE_ICONS } from '../config/api';

export default function Home({ onNav }) {
  return (
    <div className="max-w-2xl mx-auto py-4 space-y-10">

      {/* Hero */}
      <div className="slide-up text-center pt-6">
        <div className="inline-flex items-center gap-2 px-3 py-1.5 rounded-full mb-6 text-xs font-medium"
          style={{ background: 'rgba(16,185,129,0.1)', border: '1px solid rgba(16,185,129,0.2)', color: '#10B981' }}>
          <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 pulse-dot" />
          Model Online · DenseNet-121
        </div>
        <h1 className="text-3xl sm:text-4xl font-bold tracking-tight mb-3" style={{ color: 'var(--text-1)' }}>
          Pneumonia Predict AI Suite
        </h1>
        <p className="text-sm leading-relaxed max-w-md mx-auto" style={{ color: 'var(--text-3)' }}>
          Clinical-grade chest X-ray analysis. Upload a scan and receive an AI-powered diagnosis in seconds.
        </p>
      </div>

      {/* Metrics */}
      <div className="grid grid-cols-3 gap-3 slide-up delay-1">
        <Metric label="Recall" value={MODEL_METRICS.recall} sub="Pneumonia Detection" color="#10B981" />
        <Metric label="Precision" value={MODEL_METRICS.precision} sub="Positive Predictive" color="#3B82F6" />
        <Metric label="Latency" value={MODEL_METRICS.latency} sub="Per analysis" color="#8B5CF6" />
      </div>

      {/* Analysis Type Selection */}
      <div className="slide-up delay-3">
        <p className="text-[11px] font-semibold uppercase tracking-[0.1em]" style={{ color: 'var(--text-3)' }}>
          Select Analysis Type
        </p>
        <div className="grid sm:grid-cols-2 gap-3">
          <ModeCard
            id="pneumonia"
            icon="🫁"
            iconBg="rgba(239,68,68,0.12)"
            iconColor="#EF4444"
            title="Pneumonia Detection"
            description="Specialized pneumonia analysis with fast batch processing or detailed Grad-CAM heatmap."
            pill="Pneumonia Focus"
            pillColor="#EF4444"
            onClick={() => onNav('pneumonia')}
          />
          <ModeCard
            id="diseases"
            icon="📋"
            iconBg="rgba(59,130,246,0.12)"
            iconColor="#3B82F6"
            title="15 Diseases Panel"
            description="Multi-disease detection across all 15 pathologies with detailed confidence scoring."
            pill="15 Diseases"
            pillColor="#3B82F6"
            onClick={() => onNav('diseases')}
          />
        </div>
      </div>

      {/* Why We're Legit - Research Credibility */}
      <div className="grid sm:grid-cols-2 gap-3 slide-up delay-4">
        <div className="card p-4 border-l-2" style={{ borderLeftColor: '#10B981' }}>
          <p className="text-[11px] font-bold uppercase tracking-widest mb-2" style={{ color: '#10B981' }}>Real Validation</p>
          <p className="text-[10px] leading-relaxed" style={{ color: 'var(--text-3)' }}>
            Tested on <strong>3,000 independent X-rays</strong> never seen during training. No inflated metrics—just rigorous, honest validation.
          </p>
        </div>
        
        <div className="card p-4 border-l-2" style={{ borderLeftColor: '#3B82F6' }}>
          <p className="text-[11px] font-bold uppercase tracking-widest mb-2" style={{ color: '#3B82F6' }}>Privacy First</p>
          <p className="text-[10px] leading-relaxed" style={{ color: 'var(--text-3)' }}>
            All processing happens in your browser. <strong>Zero data stored</strong>. No servers. No tracking. No business model built on your data.
          </p>
        </div>

        <div className="card p-4 border-l-2" style={{ borderLeftColor: '#8B5CF6' }}>
          <p className="text-[11px] font-bold uppercase tracking-widest mb-2" style={{ color: '#8B5CF6' }}>Transparent Training</p>
          <p className="text-[10px] leading-relaxed" style={{ color: 'var(--text-3)' }}>
            DenseNet-121 architecture trained on combined dataset. Published metrics. No hidden claims. Built for education & research.
          </p>
        </div>

        <div className="card p-4 border-l-2" style={{ borderLeftColor: '#F59E0B' }}>
          <p className="text-[11px] font-bold uppercase tracking-widest mb-2" style={{ color: '#F59E0B' }}>Honest Limitations</p>
          <p className="text-[10px] leading-relaxed" style={{ color: 'var(--text-3)' }}>
            We're clear about what we are: <strong>an AI tool</strong>, not a doctor. Always verify with qualified radiologists.
          </p>
        </div>

        <div className="card p-4 border-l-2" style={{ borderLeftColor: '#06B6D4' }}>
          <p className="text-[11px] font-bold uppercase tracking-widest mb-2" style={{ color: '#06B6D4' }}>Doctor Upload Guide</p>
          <p className="text-[10px] leading-relaxed" style={{ color: 'var(--text-3)' }}>
            Share this link with doctors. They can upload <strong>JPG, PNG, DICOM (.dcm/.dicom)</strong> from Fast, Detailed, or 15-Disease Panel.
          </p>
        </div>

        <div className="card p-4 border-l-2" style={{ borderLeftColor: '#22C55E' }}>
          <p className="text-[11px] font-bold uppercase tracking-widest mb-2" style={{ color: '#22C55E' }}>Live API Capabilities</p>
          <p className="text-[10px] leading-relaxed" style={{ color: 'var(--text-3)' }}>
            Developers can verify supported formats at <strong>/capabilities</strong> and health status at <strong>/health</strong>.
          </p>
        </div>
      </div>

      {/* Important Use Cases & Limitations */}
      <div className="slide-up delay-4 pb-4 space-y-3 border-t border-white/10 pt-6">
        <div className="grid sm:grid-cols-2 gap-3">
          {/* Intended Use */}
          <div className="p-3.5 rounded-lg bg-emerald-500/5 border border-emerald-500/20">
            <p className="text-[11px] font-bold text-emerald-400 uppercase tracking-widest mb-2">Intended Use</p>
            <ul className="text-[10px] space-y-1" style={{ color: 'var(--text-3)' }}>
              <li>• Research & training purposes</li>
              <li>• Radiologist diagnostic assistance</li>
              <li>• Patient education & awareness</li>
              <li>• Model validation & testing</li>
            </ul>
          </div>

          {/* Important Limitations */}
          <div className="p-3.5 rounded-lg bg-amber-500/5 border border-amber-500/20">
            <p className="text-[11px] font-bold text-amber-400 uppercase tracking-widest mb-2">Important Limitations</p>
            <ul className="text-[10px] space-y-1" style={{ color: 'var(--text-3)' }}>
              <li>• Requires professional radiologist review</li>
              <li>• Not a replacement for clinical diagnosis</li>
              <li>• Performance varies with image quality</li>
              <li>• Not officially FDA/HIPAA authorized</li>
            </ul>
          </div>
        </div>

        <p className="text-[10px] text-center leading-relaxed px-2 py-3 rounded-lg bg-white/5" style={{ color: 'var(--text-3)' }}>
          <span style={{ color: '#F59E0B' }} className="font-semibold">Always consult qualified healthcare professionals</span> before making clinical decisions based on AI results.
        </p>
      </div>
    </div>
  );
}

function Metric({ label, value, sub, color }) {
  return (
    <div className="card lift p-4 text-center">
      <div className="text-xl font-bold mb-0.5" style={{ color }}>{value}</div>
      <div className="text-[11px] font-medium" style={{ color: 'var(--text-1)' }}>{label}</div>
      <div className="text-[10px] mt-0.5" style={{ color: 'var(--text-3)' }}>{sub}</div>
    </div>
  );
}

function ModeCard({ icon, iconBg, iconColor, title, description, pill, pillColor, onClick }) {
  return (
    <button
      onClick={onClick}
      className="card lift p-5 text-left w-full group transition-all duration-220"
      style={{ cursor: 'pointer' }}
      onMouseEnter={(e) => { e.currentTarget.style.borderColor = pillColor + '40'; }}
      onMouseLeave={(e) => { e.currentTarget.style.borderColor = 'var(--border)'; }}
    >
      <div className="flex items-start gap-3 mb-3">
        <div className="w-10 h-10 rounded-xl flex items-center justify-center flex-shrink-0 transition-transform duration-200 group-hover:scale-110"
          style={{ background: iconBg, color: iconColor }}>
          {icon}
        </div>
        <div>
          <p className="text-sm font-semibold" style={{ color: 'var(--text-1)' }}>{title}</p>
          <span className="text-[10px] font-medium px-2 py-0.5 rounded-full mt-1 inline-block"
            style={{ background: pillColor + '18', color: pillColor }}>
            {pill}
          </span>
        </div>
      </div>
      <p className="text-[12px] leading-relaxed mb-3" style={{ color: 'var(--text-3)' }}>{description}</p>
      <div className="flex items-center gap-1 text-xs font-medium" style={{ color: pillColor }}>
        Start analysis
        <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" className="transition-transform duration-200 group-hover:translate-x-1">
          <line x1="5" y1="12" x2="19" y2="12" /><polyline points="12 5 19 12 12 19" />
        </svg>
      </div>
    </button>
  );
}

function BoltIcon() {
  return <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2" /></svg>;
}
function ScopeIcon() {
  return <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><circle cx="11" cy="11" r="8" /><path d="M21 21l-4.35-4.35" /></svg>;
}
