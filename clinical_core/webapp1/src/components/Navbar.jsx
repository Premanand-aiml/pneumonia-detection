export default function Navbar({ title, onMenuToggle }) {
  return (
    <header
      className="fixed top-0 right-0 left-0 lg:left-[232px] h-[52px] flex items-center px-5 gap-4 z-10"
      style={{
        background: 'var(--bg)',
        borderBottom: '1px solid var(--border)',
        backdropFilter: 'blur(12px)',
        WebkitBackdropFilter: 'blur(12px)',
      }}
    >
      {/* Mobile hamburger */}
      <button
        onClick={onMenuToggle}
        className="lg:hidden p-1.5 rounded-lg transition-colors"
        style={{ color: 'var(--text-3)' }}
      >
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
          <line x1="3" y1="6" x2="21" y2="6" />
          <line x1="3" y1="12" x2="21" y2="12" />
          <line x1="3" y1="18" x2="21" y2="18" />
        </svg>
      </button>

      {/* Breadcrumb */}
      <div className="flex items-center gap-2">
        <span className="text-xs" style={{ color: 'var(--text-3)' }}>Pneumonia Predict AI</span>
        <span style={{ color: 'var(--text-3)' }}>/</span>
        <span className="text-xs font-medium" style={{ color: 'var(--text-1)' }}>{title}</span>
      </div>

      <div className="flex-1" />

      {/* Security Shield */}
      <div className="group relative flex items-center gap-1.5 px-3 py-1.5 rounded-full cursor-default transition-all duration-300 hover:bg-emerald-500/10"
        style={{ border: '1px solid rgba(16, 185, 129, 0.2)' }}>
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#10B981" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
          <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"></path>
          <path d="M9 12l2 2 4-4"></path>
        </svg>
        <span className="text-[10px] font-bold hidden sm:block uppercase tracking-wider" style={{ color: '#10B981', letterSpacing: '0.05em' }}>Research Prototype</span>
        
        {/* Enhanced Privacy & Data Section */}
        <div className="absolute top-full right-0 mt-3 w-80 rounded-xl opacity-0 pointer-events-none group-hover:opacity-100 transition-all duration-300 z-50 shadow-2xl translate-y-2 group-hover:translate-y-0 overflow-hidden"
          style={{ 
            background: 'var(--surface)', 
            border: '1px solid rgba(16, 185, 129, 0.15)',
            boxShadow: '0 20px 40px rgba(0,0,0,0.5)'
          }}>
          
          {/* Image Section */}
          <div className="h-32 bg-gradient-to-br from-emerald-500/10 to-teal-500/10 flex items-center justify-center relative overflow-hidden">
            <img 
              src="/1775668531997.png" 
              alt="Data Privacy" 
              className="h-full w-full object-cover opacity-90"
              onError={(e) => {
                e.target.style.display = 'none';
              }}
            />
            <div className="absolute inset-0 flex items-center justify-center"
              style={{ background: 'linear-gradient(135deg, rgba(16,185,129,0.2), rgba(20,184,166,0.2))' }}>
              <svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="#10B981" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
                <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"></path>
                <path d="M9 12l2 2 4-4"></path>
              </svg>
            </div>
          </div>
          
          {/* Text Section */}
          <div className="p-4 space-y-3">
            <div>
              <p className="text-[11px] font-bold text-emerald-400 uppercase tracking-widest mb-1">Local Processing</p>
              <p className="text-[10px] leading-relaxed" style={{ color: 'var(--text-3)' }}>
                Scan data is processed in memory for analysis and is not permanently stored by this application. The uploaded image is discarded after the request is processed.
              </p>
            </div>

            <div className="border-t border-white/10 pt-3">
              <p className="text-[10px] font-semibold text-amber-300 mb-2">Data Protection</p>
              <ul className="text-[9px] space-y-1.5" style={{ color: 'var(--text-3)' }}>
                <li className="flex items-start gap-2">
                  <span className="text-emerald-400 font-bold mt-0.5">✓</span>
                  <span>Zero data retention - nothing stored after session</span>
                </li>
                <li className="flex items-start gap-2">
                  <span className="text-emerald-400 font-bold mt-0.5">✓</span>
                  <span>No tracking or analytics on patient data</span>
                </li>
                <li className="flex items-start gap-2">
                  <span className="text-emerald-400 font-bold mt-0.5">✓</span>
                  <span>HTTPS encryption for all connections</span>
                </li>
              </ul>
            </div>

            <div className="border-t border-white/10 pt-3">
              <p className="text-[10px] font-semibold text-blue-400 mb-1">Legal Notice</p>
              <p className="text-[9px]" style={{ color: 'var(--text-3)' }}>
                This is a research prototype and not a medical diagnosis. Results must be reviewed by a qualified radiologist.
              </p>
            </div>
          </div>
        </div>
      </div>
    </header>
  );
}
