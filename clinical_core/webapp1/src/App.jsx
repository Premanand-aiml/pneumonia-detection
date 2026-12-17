import { useEffect, useState, lazy, Suspense } from 'react';
import { ThemeProvider } from './context/ThemeContext';
import Sidebar from './components/Sidebar';
import Navbar from './components/Navbar';
import Home from './pages/Home';

// Lazy load pages - load only when needed (reduces initial bundle from ~1MB to ~300KB)
const PneumoniaMode = lazy(() => import('./pages/PneumoniaMode'));
const DiseasesPanel = lazy(() => import('./pages/DiseasesPanel'));
const FastAnalysis = lazy(() => import('./pages/FastAnalysis'));
const DetailedAnalysis = lazy(() => import('./pages/DetailedAnalysis'));

// Loading fallback component
function LoadingFallback() {
  return (
    <div className="flex items-center justify-center min-h-screen">
      <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-emerald-500"></div>
    </div>
  );
}

const PAGE_TITLES = {
  home: 'Home',
  pneumonia: 'Pneumonia Detection',
  diseases: '15 Diseases Panel',
  fast: 'Fast Analysis',
  detailed: 'Detailed Analysis',
};

const VALID_PAGES = new Set(['home', 'pneumonia', 'diseases', 'fast', 'detailed']);

function pageFromHash() {
  const raw = (window.location.hash || '').replace(/^#/, '').trim();
  return VALID_PAGES.has(raw) ? raw : 'home';
}

function Shell() {
  const [page, setPage] = useState(() => pageFromHash());
  const [mobile, setMobile] = useState(false);

  useEffect(() => {
    const initial = pageFromHash();

    // Build a stable in-app history stack so browser back/gesture works inside the app first.
    if (initial === 'home') {
      window.history.replaceState({ page: 'home', __app: true }, '', '#home');
      setPage('home');
    } else {
      // User may open a deep app page directly; make Home the previous in-app step.
      window.history.replaceState({ page: 'home', __app: true }, '', '#home');
      window.history.pushState({ page: initial, __app: true }, '', `#${initial}`);
      setPage(initial);
    }

    const onPopState = (event) => {
      const statePage = event.state?.page;
      if (statePage && VALID_PAGES.has(statePage)) {
        setPage(statePage);
      } else {
        const fromHash = pageFromHash();
        setPage(fromHash);
      }
      setMobile(false);
    };

    window.addEventListener('popstate', onPopState);

    return () => window.removeEventListener('popstate', onPopState);
  }, []);

  const nav = (id, options = {}) => {
    if (!VALID_PAGES.has(id)) return;
    if (id === page && !options.force) {
      setMobile(false);
      return;
    }

    window.history.pushState({ page: id, __app: true }, '', `#${id}`);
    setPage(id);
    setMobile(false);
  };

  const back = () => nav('home');
  const backToPneumonia = () => nav('pneumonia');

  const renderPage = () => {
    switch (page) {
      case 'pneumonia': return <PneumoniaMode key="pneumonia" onNav={nav} onBack={back} />;
      case 'diseases':  return <DiseasesPanel key="diseases" onBack={back} />;
      case 'fast':      return <FastAnalysis key="fast" />;
      case 'detailed':  return <DetailedAnalysis key="detailed" />;
      default:          return <Home onNav={nav} />;
    }
  };

  return (
    <div className="min-h-screen" style={{ background: 'var(--bg)' }}>
      <Sidebar active={page} onNav={nav} mobileOpen={mobile} onClose={() => setMobile(false)} />
      <div className="lg:pl-[232px] min-h-screen flex flex-col">
        <Navbar title={PAGE_TITLES[page]} onMenuToggle={() => setMobile((v) => !v)} />
        <main className="flex-1 pt-[52px]">
          <div className="max-w-5xl mx-auto px-5 py-7">
            <Suspense fallback={<LoadingFallback />}>
              {renderPage()}
            </Suspense>
          </div>
        </main>
      </div>
    </div>
  );
}

export default function App() {
  return (
    <ThemeProvider>
      <Shell />
    </ThemeProvider>
  );
}
