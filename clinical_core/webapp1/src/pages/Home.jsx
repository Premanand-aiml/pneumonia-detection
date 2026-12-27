import { MODEL_METRICS } from '../config/api';

export default function Home({ onNav }) {
  return (
    <div className="max-w-2xl mx-auto py-4 space-y-10">

      {/* Hero */}
      <div className="slide-up text-center pt-6">
        <div className="inline-flex items-center gap-2 px-3 py-1.5 rounded-full mb-6 text-xs font-medium"
          style={{ background: 'rgba(245,158,11,0.1)', border: '1px solid rgba(245,158,11,0.25)', color: '#F59E0B' }}>
          <span className="w-1.5 h-1.5 rounded-full bg-amber-400 pulse-dot" />
          Research Prototype · DenseNet-121
        </div>
        <h1 className="text-3xl sm:text-4xl font-bold tracking-tight mb-3" style={{ color: 'var(--text-1)' }}>
          Pneumonia Predict AI
        </h1>
        <p className="text-sm leading-relaxed max-w-md mx-auto" style={{ color: 'var(--text-3)' }}>
          A research prototype for 15-label chest X-ray analysis with Grad-CAM heatmaps.
          Not a medical device and not clinically validated.
        </p>
      </div>

      {/* Metrics */}
      <div className="grid grid-cols-3 gap-3 slide-up delay-1">
        <Metric label="Recall" value={MODEL_METRICS.recall} sub="Startup-log figure (thr 0.15)" color="#10B981" />
        <Metric label="Precision" value={MODEL_METRICS.precision} sub="Startup-log figure (thr 0.15)" color="#3B82F6" />
        <Metric label="Latency" value={MODEL_METRICS.latency} sub="Project-reported" color="#8B5CF6" />
      </div>

      <div className="card p-3 text-center slide-up delay-2">
        <p className="text-[11px] leading-relaxed" style={{ color: 'var(--text-3)' }}>
          <strong style={{ color: 'var(--text-1)' }}>Paper-reported held-out results:</strong> 94.75% sensitivity ·
          83.11% specificity · 74.52% precision · 0.8343 F1 at threshold 0.30 on 3,000 images
          (as reported in the co-authored paper; not independently reproduced here).
        </p>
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
            description="Fast batch scoring (up to 10 images) or detailed single-image analysis with Grad-CAM heatmap."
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
            description="View the model's sigmoid score for each of the 15 output labels."
            pill="15 Outputs"
            pillColor="#3B82F6"
            onClick={() => onNav('diseases')}
          />
        </div>
      </div>

      {/* Research notes */}
      <div className="grid sm:grid-cols-2 gap-3 slide-up delay-4">
        <div className="card p-4 border-l-2" style={{ borderLeftColor: '#10B981' }}>
          <p className="text-[11px] font-bold uppercase tracking-widest mb-2" style={{ color: '#10B981' }}>Paper-Reported Evaluation</p>
          <p className="text-[10px] leading-relaxed" style={{ color: 'var(--text-3)' }}>
            The co-authored paper reports <strong>94.75% sensitivity / 83.11% specificity</strong> at threshold 0.30 on 3,000 held-out images.
            These results have not been independently reproduced in this repository.
          </p>
        </div>

        <div className="card p-4 border-l-2" style={{ borderLeftColor: '#3B82F6' }}>
          <p className="text-[11px] font-bold uppercase tracking-widest mb-2" style={{ color: '#3B82F6' }}>Privacy-Minded Demo</p>
          <p className="text-[10px] leading-relaxed" style={{ color: 'var(--text-3)' }}>
            Uploaded images are sent to the demo's FastAPI backend and processed in memory. No accounts, no database,
            and no analytics scripts. <strong>Do not upload real patient data.</strong>
          </p>
        </div>

        <div className="card p-4 border-l-2" style={{ borderLeftColor: '#8B5CF6' }}>
          <p className="text-[11px] font-bold uppercase tracking-widest mb-2" style={{ color: '#8B5CF6' }}>Transparent Training</p>
          <p className="text-[10px] leading-relaxed" style={{ color: 'var(--text-3)' }}>
            DenseNet-121 fine-tuned on a combined dataset of 20,216 images. Metrics, committed evaluation artifacts,
            and limitations are documented in the repository.
          </p>
        </div>

        <div className="card p-4 border-l-2" style={{ borderLeftColor: '#F59E0B' }}>
          <p className="text-[11px] font-bold uppercase tracking-widest mb-2" style={{ color: '#F59E0B' }}>Honest Limitations</p>
          <p className="text-[10px] leading-relaxed" style={{ color: 'var(--text-3)' }}>
            This is a research prototype, not a diagnostic tool or a medical device. It is not clinically validated or FDA-cleared,
            and its outputs can be wrong.
          </p>
        </div>

        <div className="card p-4 border-l-2" style={{ borderLeftColor: '#06B6D4' }}>
          <p className="text-[11px] font-bold uppercase tracking-widest mb-2" style={{ color: '#06B6D4' }}>Input Formats</p>
          <p className="text-[10px] leading-relaxed" style={{ color: 'var(--text-3)' }}>
            JPG, PNG, and DICOM (.dcm/.dicom) files can be used in the Fast batch, Detailed Grad-CAM,
            and 15-Output views.
          </p>
        </div>

        <div className="card p-4 border-l-2" style={{ borderLeftColor: '#22C55E' }}>
          <p className="text-[11px] font-bold uppercase tracking-widest mb-2" style={{ color: '#22C55E' }}>API & Health</p>
          <p className="text-[10px] leading-relaxed" style={{ color: 'var(--text-3)' }}>
            Backend status is available at <strong>/health</strong>, supported formats at <strong>/capabilities</strong>,
            and interactive API docs at <strong>/docs</strong>.
          </p>
        </div>
      </div>

      {/* Intended use & limitations */}
      <div className="slide-up delay-4 pb-4 space-y-3 border-t border-white/10 pt-6">
        <div className="grid sm:grid-cols-2 gap-3">
          <div className="p-3.5 rounded-lg bg-emerald-500/5 border border-emerald-500/20">
            <p className="text-[11px] font-bold text-emerald-400 uppercase tracking-widest mb-2">Intended Use</p>
            <ul className="text-[10px] space-y-1" style={{ color: 'var(--text-3)' }}>
              <li>• Research & education</li>
              <li>• Model debugging & heatmap exploration</li>
              <li>• Studying medical AI limitations</li>
              <li>• Not for clinical diagnosis or patient care</li>
            </ul>
          </div>

          <div className="p-3.5 rounded-lg bg-amber-500/5 border border-amber-500/20">
            <p className="text-[11px] font-bold text-amber-400 uppercase tracking-widest mb-2">Important Limitations</p>
            <ul className="text-[10px] space-y-1" style={{ color: 'var(--text-3)' }}>
              <li>• Not a medical device; not clinically validated</li>
              <li>• Outputs are statistical scores, not diagnoses</li>
              <li>• Performance varies with image quality and population</li>
              <li>• CLIP input check is disabled on the public demo</li>
            </ul>
          </div>
        </div>

        <p className="text-[10px] text-center leading-relaxed px-2 py-3 rounded-lg bg-white/5" style={{ color: 'var(--text-3)' }}>
          <span style={{ color: '#F59E0B' }} className="font-semibold">For research and educational use only</span> — do not use model outputs for clinical decisions.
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
