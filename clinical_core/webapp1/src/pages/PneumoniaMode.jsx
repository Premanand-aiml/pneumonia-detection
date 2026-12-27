export default function PneumoniaMode({ onNav, onBack }) {
  return (
    <div className="max-w-2xl mx-auto py-4 space-y-10">
      
      {/* Header */}
      <div className="slide-up text-center pt-6">
        <div className="inline-flex items-center gap-2 px-3 py-1.5 rounded-full mb-6 text-xs font-medium"
          style={{ background: 'rgba(239,68,68,0.1)', border: '1px solid rgba(239,68,68,0.2)', color: '#EF4444' }}>
          <span className="w-1.5 h-1.5 rounded-full bg-red-400 pulse-dot" />
          Pneumonia Detection Mode
        </div>
        <h1 className="text-3xl sm:text-4xl font-bold tracking-tight mb-3" style={{ color: 'var(--text-1)' }}>
          🫁 Pneumonia Analysis
        </h1>
        <p className="text-sm leading-relaxed max-w-md mx-auto" style={{ color: 'var(--text-3)' }}>
          Choose your analysis approach for pneumonia detection
        </p>
      </div>

      {/* Analysis Options */}
      <div className="space-y-3 slide-up delay-2">
        <p className="text-[11px] font-semibold uppercase tracking-[0.1em]" style={{ color: 'var(--text-3)' }}>
          Select Analysis Type
        </p>
        <div className="grid sm:grid-cols-2 gap-3">
          <AnalysisCard
            icon="⚡"
            iconBg="rgba(59,130,246,0.12)"
            iconColor="#3B82F6"
            title="Fast Analysis"
            description="Batch upload up to 10 X-ray images. Get rapid screening results in one pass."
            pill="Up to 10 images"
            pillColor="#3B82F6"
            onClick={() => onNav('fast')}
          />
          <AnalysisCard
            icon="🔬"
            iconBg="rgba(16,185,129,0.12)"
            iconColor="#10B981"
            title="Detailed Analysis"
            description="Deep single-image analysis with Grad-CAM heatmap visualization."
            pill="Grad-CAM · Probability band"
            pillColor="#10B981"
            onClick={() => onNav('detailed')}
          />
        </div>
      </div>

      {/* Back Button */}
      <div className="slide-up delay-3 text-center pb-4">
        <button
          onClick={onBack}
          className="text-sm px-4 py-2 rounded-lg transition-all"
          style={{
            background: 'rgba(100, 116, 139, 0.1)',
            color: 'var(--text-2)',
            border: '1px solid var(--border)',
          }}
          onMouseEnter={(e) => {
            e.currentTarget.style.background = 'rgba(100, 116, 139, 0.2)';
          }}
          onMouseLeave={(e) => {
            e.currentTarget.style.background = 'rgba(100, 116, 139, 0.1)';
          }}
        >
          ← Back to Home
        </button>
      </div>
    </div>
  );
}

function AnalysisCard({ icon, iconBg, iconColor, title, description, pill, pillColor, onClick }) {
  return (
    <button
      onClick={onClick}
      className="card lift p-5 text-left w-full group transition-all duration-220"
      style={{ cursor: 'pointer' }}
      onMouseEnter={(e) => { e.currentTarget.style.borderColor = pillColor + '40'; }}
      onMouseLeave={(e) => { e.currentTarget.style.borderColor = 'var(--border)'; }}
    >
      <div className="flex items-start gap-3 mb-3">
        <div className="w-10 h-10 rounded-xl flex items-center justify-center flex-shrink-0 text-lg transition-transform duration-200 group-hover:scale-110"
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
