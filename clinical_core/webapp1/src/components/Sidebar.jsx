import { useTheme } from '../context/ThemeContext';

const NAV = [
  {
    id: 'home',
    label: 'Home',
    icon: <HomeIcon />,
  },
  {
    id: 'pneumonia',
    label: 'Pneumonia',
    sub: 'Specialized Focus',
    icon: <PneumoniaIcon />,
  },
  {
    id: 'diseases',
    label: '15 Diseases',
    sub: 'Multi-Pathology',
    icon: <DiseaseIcon />,
  },
];

export default function Sidebar({ active, onNav, mobileOpen, onClose }) {
  const { theme, toggle } = useTheme();
  const isDark = theme === 'dark';

  return (
    <>
      {mobileOpen && (
        <div className="fixed inset-0 bg-black/50 z-20 lg:hidden" onClick={onClose} />
      )}
      <aside
        className={`fixed top-0 left-0 h-full w-[232px] flex flex-col z-30 transition-transform duration-300
          ${mobileOpen ? 'translate-x-0' : '-translate-x-full lg:translate-x-0'}`}
        style={{ background: 'var(--bg)', borderRight: '1px solid var(--border)' }}
      >
        {/* Logo */}
        <div className="px-5 pt-5 pb-4" style={{ borderBottom: '1px solid var(--border)' }}>
          <button 
            onClick={() => onNav('home')}
            className="w-full flex items-center gap-3 p-0 rounded-lg transition-all duration-200 hover:opacity-80 cursor-pointer"
          >
            <img 
              src="/favicon.svg" 
              alt="Pneumonia Predict AI" 
              className="w-10 h-10 flex-shrink-0"
            />
            <div className="text-left min-w-0">
              <p className="text-[13px] font-bold tracking-tight" style={{ color: 'var(--text-1)' }}>Pneumonia Predict AI</p>
              <p className="text-[9px] font-semibold tracking-[0.1em] uppercase" style={{ color: 'var(--text-3)' }}>Radiology Suite</p>
            </div>
          </button>
        </div>

        {/* Nav */}
        <nav className="flex-1 px-3 py-4 space-y-0.5 overflow-y-auto">
          {NAV.map((item, i) => {
            const isActive = active === item.id;
            return (
              <button
                key={item.id}
                onClick={() => { onNav(item.id); onClose(); }}
                className="w-full flex items-center gap-3 px-3 py-2.5 rounded-xl text-left transition-all duration-200"
                style={{
                  background: isActive ? 'rgba(16,185,129,0.09)' : 'transparent',
                  border: isActive ? '1px solid rgba(16,185,129,0.22)' : '1px solid transparent',
                  boxShadow: isActive ? '0 0 0 1px rgba(16,185,129,0.15) inset' : 'none',
                }}
              >
                <span style={{ color: isActive ? '#10B981' : 'var(--text-3)' }}>{item.icon}</span>
                <div className="flex-1 min-w-0">
                  <p className="text-[13px] font-medium leading-tight" style={{ color: isActive ? '#10B981' : 'var(--text-1)' }}>
                    {item.label}
                  </p>
                  {item.sub && (
                    <p className="text-[10px] mt-0.5 leading-none" style={{ color: 'var(--text-3)' }}>{item.sub}</p>
                  )}
                </div>
                {isActive && (
                  <div className="w-1 h-4 rounded-full" style={{ background: '#10B981' }} />
                )}
              </button>
            );
          })}

          {/* Status */}
          <div className="pt-5">
            <p className="px-3 pb-2 text-[9px] font-semibold uppercase tracking-[0.1em]" style={{ color: 'var(--text-3)' }}>Status</p>
            <div className="card px-3 py-2.5 space-y-2.5">
              <Dot label="AI Model" value="Connected" />
              <Dot label="Server" value="Online" />
            </div>
          </div>
        </nav>

        {/* Bottom: theme toggle */}
        <div className="px-3 pb-4 pt-2" style={{ borderTop: '1px solid var(--border)' }}>
          <button
            onClick={toggle}
            className="w-full flex items-center gap-3 px-3 py-2.5 rounded-xl text-[13px] font-medium transition-all duration-200"
            style={{
              background: 'var(--surface)',
              border: '1px solid var(--border)',
              color: 'var(--text-2)',
            }}
            onMouseEnter={(e) => { e.currentTarget.style.borderColor = 'var(--border-2)'; }}
            onMouseLeave={(e) => { e.currentTarget.style.borderColor = 'var(--border)'; }}
          >
            {isDark ? <SunIcon /> : <MoonIcon />}
            {isDark ? 'Light Mode' : 'Dark Mode'}
          </button>
        </div>
      </aside>
    </>
  );
}

function Dot({ label, value }) {
  return (
    <div className="flex items-center justify-between">
      <span className="text-[11px]" style={{ color: 'var(--text-3)' }}>{label}</span>
      <div className="flex items-center gap-1.5">
        <span className="w-1.5 h-1.5 rounded-full pulse-dot bg-emerald-400" />
        <span className="text-[11px] font-medium text-emerald-400">{value}</span>
      </div>
    </div>
  );
}

function HomeIcon() {
  return <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round"><path d="M3 9l9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z" /><polyline points="9 22 9 12 15 12 15 22" /></svg>;
}
function PneumoniaIcon() {
  return <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round"><path d="M12 2c1.1 0 2 .9 2 2v8c0 1.1.9 2 2 2h6c0-5.5-4.5-10-10-10zm0 18c-3.3 0-6-2.7-6-6 0-.5.1-1 .2-1.5C2.9 10.2.5 6.9.5 3c0-1.1.9-2 2-2 1.1 0 2 .9 2 2 0 1.1-.9 2-2 2 1.1 0 2 .9 2 2 0 1.1.9 2 2 2s2-.9 2-2c0-1.1.9-2 2-2s2 .9 2 2" /></svg>;
}
function DiseaseIcon() {
  return <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round"><path d="M9 11H7v5h2v-5zm4-7H11v12h2V4zm4 3h-2v9h2V7z" /><rect x="3" y="2" width="18" height="20" rx="2" ry="2" /></svg>;
}
function ScopeIcon() {
  return <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round"><circle cx="11" cy="11" r="8" /><path d="M21 21l-4.35-4.35" /></svg>;
}
function BoltIcon() {
  return <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2" /></svg>;
}
function SunIcon() {
  return <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round"><circle cx="12" cy="12" r="5" /><line x1="12" y1="1" x2="12" y2="3" /><line x1="12" y1="21" x2="12" y2="23" /><line x1="4.22" y1="4.22" x2="5.64" y2="5.64" /><line x1="18.36" y1="18.36" x2="19.78" y2="19.78" /><line x1="1" y1="12" x2="3" y2="12" /><line x1="21" y1="12" x2="23" y2="12" /><line x1="4.22" y1="19.78" x2="5.64" y2="18.36" /><line x1="18.36" y1="5.64" x2="19.78" y2="4.22" /></svg>;
}
function MoonIcon() {
  return <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z" /></svg>;
}
