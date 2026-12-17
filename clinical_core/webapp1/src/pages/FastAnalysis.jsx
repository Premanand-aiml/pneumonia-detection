import { useState, useRef } from 'react';
import { API_BASE_URL } from '../config/api';
import { mockFastResults } from '../hooks/usePrediction';
import StatusBadge from '../components/StatusBadge';

const USE_MOCK = false;

function isSupportedXrayFile(file) {
  if (!file) return false;
  const name = (file.name || '').toLowerCase();
  const byExt = ['.jpg', '.jpeg', '.png', '.dcm', '.dicom'].some((ext) => name.endsWith(ext));
  const byMime = ['image/jpeg', 'image/png', 'image/jpg', 'application/dicom'].includes(file.type);
  return byExt || byMime;
}

export default function FastAnalysis() {
  const [step, setStep] = useState('upload'); // 'upload' | 'loading' | 'results'
  const [files, setFiles] = useState([]);
  const [results, setResults] = useState(null);
  const [error, setError] = useState('');

  const handleRun = async () => {
    if (files.length === 0) { setError('Please upload at least one X-ray image.'); return; }
    setError('');
    setStep('loading');
    
    if (USE_MOCK) {
      await new Promise((r) => setTimeout(r, 2000));
      setResults(mockFastResults(files));
      setStep('results');
    } else {
      try {
        // Batch process each file separately
        const allResults = [];
        const rejectedFiles = [];
        
        for (const f of files) {
          const fd = new FormData();
          fd.append('file', f);
          const res = await fetch(`${API_BASE_URL}/predict_dicom`, { method: 'POST', body: fd });
          const data = await res.json();
          console.log('🔵 FastAnalysis API Response:', data);
          
          // Check if image was rejected as non-chest
          if (data.status === 'rejected') {
            console.warn(`⚠️  Image rejected: ${f.name} - ${data.message}`);
            rejectedFiles.push({
              name: f.name,
              reason: data.message || 'Not a valid chest X-ray'
            });
            continue;
          }
          
          if (!res.ok) {
            console.error('Single file analysis failed:', data);
            rejectedFiles.push({
              name: f.name,
              reason: data.detail || 'Analysis failed'
            });
            continue;
          }
          
          // Transform API response: {"predictions": {"Pneumonia": "85.5%", ...}} 
          // into format ResultsView expects: {"filename": "...", "predictions": [prob0, prob1, ...]}
          const predictions = data.predictions || {};
          
          // Extract numeric values from percentage strings and map to 15-disease array
          const predArray = new Array(15).fill(0);
          Object.entries(predictions).forEach(([diseaseName, percentStr]) => {
            const prob = parseFloat(percentStr) / 100;
            // Map disease name back to index (Pneumonia=0 is special)
            if (diseaseName.toLowerCase() === 'pneumonia' || diseaseName === 'Pneumonia') {
              predArray[0] = prob;
            }
            // For other diseases, try to match (in real app, API could return indices)
          });
          
          const result = {
            filename: f.name,
            predictions: predArray,
            raw_predictions: predictions,
            pneumonia_confidence: typeof data.pneumonia_positive_confidence === 'number'
              ? data.pneumonia_positive_confidence
              : (typeof data.pneumonia_confidence === 'number' ? data.pneumonia_confidence : null)
          };
          console.log('✅ Transformed result:', result);
          allResults.push(result);
        }
        
        // Show rejection warnings if any
        if (rejectedFiles.length > 0) {
          const rejectionMsg = rejectedFiles.map(rf => `${rf.name}: ${rf.reason}`).join(' | ');
          alert(`⚠️  Some files were rejected:\n\n${rejectionMsg}`);
        }
        
        if (allResults.length === 0) {
          setStep('upload');
          return;
        }
        
        console.log('📊 All results:', allResults);
        setResults(allResults);
        setStep('results');
      } catch (err) {
        console.error('❌ Error:', err);
        alert('Analysis failed: ' + err.message);
        setStep('upload');
        return;
      }
    }
  };

  const handleReset = () => {
    setFiles([]);
    setResults(null);
    setError('');
    setStep('upload');
  };

  if (step === 'loading') return <LoadingView />;
  if (step === 'results') return <ResultsView results={results} onBack={handleReset} />;

  return (
    <UploadView
      files={files}
      setFiles={setFiles}
      error={error}
      setError={setError}
      onRun={handleRun}
    />
  );
}

/* ─── Upload Step ─────────────────────────────────────── */
function UploadView({ files, setFiles, error, setError, onRun }) {
  const inputRef = useRef(null);
  const [dragging, setDragging] = useState(false);

  const addFiles = (incoming) => {
    const valid = incoming.filter((f) => isSupportedXrayFile(f));
    if (valid.length < incoming.length) setError('Some files were skipped - only JPG, PNG, DCM, DICOM allowed.');
    else setError('');
    setFiles((prev) => [...prev, ...valid].slice(0, 10));
  };

  const remove = (i) => setFiles((prev) => prev.filter((_, idx) => idx !== i));

  return (
    <div className="max-w-xl mx-auto py-4 space-y-6 slide-up">
      {/* Header */}
      <div>
        <div className="flex items-center gap-2.5 mb-1">
          <div className="w-8 h-8 rounded-xl flex items-center justify-center"
            style={{ background: 'rgba(59,130,246,0.12)', color: '#3B82F6' }}>
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2" /></svg>
          </div>
          <h1 className="text-lg font-bold" style={{ color: 'var(--text-1)' }}>Fast Analysis</h1>
        </div>
        <p className="text-sm" style={{ color: 'var(--text-3)' }}>Upload up to 10 chest X-ray images for rapid batch screening.</p>
      </div>

      {/* Drop zone */}
      <div
        onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => { e.preventDefault(); setDragging(false); addFiles(Array.from(e.dataTransfer.files)); }}
        onClick={() => inputRef.current?.click()}
        className="rounded-2xl border-2 border-dashed p-10 text-center cursor-pointer transition-all duration-200"
        style={{
          borderColor: dragging ? '#3B82F6' : error ? '#F87171' : 'var(--border-2)',
          background: dragging ? 'rgba(59,130,246,0.05)' : 'var(--surface)',
        }}
      >
        <input ref={inputRef} type="file" accept=".jpg,.jpeg,.png,.dcm,.dicom,image/jpeg,image/png,application/dicom" multiple
          onChange={(e) => { addFiles(Array.from(e.target.files)); e.target.value = ''; }}
          className="sr-only" />
        <div className="flex flex-col items-center gap-3">
          <div className="w-12 h-12 rounded-2xl flex items-center justify-center transition-colors duration-200"
            style={{ background: dragging ? 'rgba(59,130,246,0.15)' : 'var(--surface-2)', color: dragging ? '#3B82F6' : 'var(--text-3)' }}>
            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round">
              <polyline points="16 16 12 12 8 16" />
              <line x1="12" y1="12" x2="12" y2="21" />
              <path d="M20.39 18.39A5 5 0 0 0 18 9h-1.26A8 8 0 1 0 3 16.3" />
            </svg>
          </div>
          <div>
            <p className="text-sm font-medium" style={{ color: 'var(--text-1)' }}>
              {dragging ? 'Drop files here' : 'Drag & drop X-rays here'}
            </p>
            <p className="text-xs mt-0.5" style={{ color: 'var(--text-3)' }}>
              JPG, PNG, DICOM · Max 10 images · {10 - files.length} remaining
            </p>
          </div>
          <span className="btn-ghost text-xs py-2 px-4 pointer-events-none">Browse Files</span>
        </div>
      </div>

      {error && (
        <p className="text-xs flex items-center gap-1.5 text-red-400">
          <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round"><circle cx="12" cy="12" r="10" /><line x1="12" y1="8" x2="12" y2="12" /><line x1="12" y1="16" x2="12.01" y2="16" /></svg>
          {error}
        </p>
      )}

      {/* File list */}
      {files.length > 0 && (
        <div className="space-y-1.5 fade-in">
          <div className="flex justify-between items-center">
            <p className="text-xs font-medium" style={{ color: 'var(--text-2)' }}>{files.length} file{files.length !== 1 ? 's' : ''} queued</p>
            <button onClick={() => setFiles([])} className="text-xs" style={{ color: 'var(--text-3)' }}>Clear all</button>
          </div>
          {files.map((f, i) => (
            <div key={i} className="card flex items-center gap-3 px-3 py-2.5">
              <div className="w-8 h-8 rounded-lg flex items-center justify-center flex-shrink-0"
                style={{ background: 'rgba(59,130,246,0.1)', color: '#3B82F6' }}>
                <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                  <rect x="3" y="3" width="18" height="18" rx="2" /><circle cx="8.5" cy="8.5" r="1.5" /><polyline points="21 15 16 10 5 21" />
                </svg>
              </div>
              <div className="flex-1 min-w-0">
                <p className="text-xs font-medium truncate" style={{ color: 'var(--text-1)' }}>{f.name}</p>
                <p className="text-[10px]" style={{ color: 'var(--text-3)' }}>{(f.size / 1024).toFixed(0)} KB</p>
              </div>
              <button onClick={() => remove(i)} className="p-1 rounded text-red-400 opacity-50 hover:opacity-100 transition-opacity">
                <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round"><line x1="18" y1="6" x2="6" y2="18" /><line x1="6" y1="6" x2="18" y2="18" /></svg>
              </button>
            </div>
          ))}
        </div>
      )}

      <button onClick={onRun} disabled={files.length === 0} className="btn-green w-full justify-center py-3 text-sm">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"><polygon points="5 3 19 12 5 21 5 3" /></svg>
        Run Fast Analysis {files.length > 0 && `· ${files.length} image${files.length !== 1 ? 's' : ''}`}
      </button>
    </div>
  );
}

/* ─── Loading Step ────────────────────────────────────── */
function LoadingView() {
  return (
    <div className="flex flex-col items-center justify-center min-h-[50vh] gap-5 fade-in">
      <div className="relative w-14 h-14">
        <div className="absolute inset-0 rounded-full" style={{ border: '2px solid var(--border)' }} />
        <div className="absolute inset-0 rounded-full border-2 border-transparent border-t-emerald-400 spin" />
        <div className="absolute inset-2 rounded-full border border-transparent border-t-emerald-400/40 spin" style={{ animationDuration: '0.7s' }} />
      </div>
      <div className="text-center">
        <p className="text-sm font-semibold" style={{ color: 'var(--text-1)' }}>Analyzing images…</p>
        <p className="text-xs mt-1" style={{ color: 'var(--text-3)' }}>Running DenseNet-121 inference</p>
      </div>
    </div>
  );
}

/* ─── Results Step ────────────────────────────────────── */
function ResultsView({ results, onBack }) {
  // results is now directly an array of {filename, predictions: [...], raw_predictions: {}}
  if (!results || results.length === 0) {
    return (
      <div className="max-w-3xl mx-auto py-4 text-center">
        <p style={{ color: 'var(--text-2)' }}>No results to display</p>
        <button onClick={onBack} className="mt-4 px-4 py-2 rounded-lg" style={{ background: 'var(--surface)', border: '1px solid var(--border)' }}>
          Go Back
        </button>
      </div>
    );
  }

  // Count pneumonia cases
  const pneumoniaCases = results.filter((r) => {
    const backendScore = typeof r.pneumonia_confidence === 'number' ? r.pneumonia_confidence * 100 : null;
    const parsedScore = r.raw_predictions ? parseFloat(r.raw_predictions['Pneumonia/Infiltrate'] || '0') : 0;
    const score = backendScore != null ? backendScore : parsedScore;
    return score > 15;
  }).length;
  const normalCases = results.length - pneumoniaCases;

  return (
    <div className="max-w-5xl mx-auto py-4 space-y-5 slide-up">
      {/* Header */}
      <div className="flex items-center justify-between flex-wrap gap-3">
        <div>
          <h2 className="text-lg font-bold" style={{ color: 'var(--text-1)' }}>Batch Analysis Results</h2>
          <p className="text-xs mt-0.5" style={{ color: 'var(--text-3)' }}>Fast screening · {results.length} image{results.length !== 1 ? 's' : ''}</p>
        </div>
        <button onClick={onBack} className="text-xs py-2 px-3 rounded-lg transition-all" style={{ background: 'var(--surface)', border: '1px solid var(--border)', color: 'var(--text-2)' }}>
          ← New Analysis
        </button>
      </div>

      {/* Summary Cards */}
      <div className="grid grid-cols-3 gap-3">
        <SummaryCard label="Total Scanned" value={results.length} color="#3B82F6" />
        <SummaryCard label="Normal" value={normalCases} color="#10B981" />
        <SummaryCard label="Pneumonia Risk" value={pneumoniaCases} color={pneumoniaCases > 0 ? '#EF4444' : '#6B7280'} />
      </div>

      {/* Results Table */}
      <div className="card overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead style={{ background: 'var(--surface-2)', borderBottom: '1px solid var(--border)' }}>
              <tr>
                <th className="px-4 py-3 text-left font-semibold" style={{ color: 'var(--text-2)' }}>#</th>
                <th className="px-4 py-3 text-left font-semibold" style={{ color: 'var(--text-2)' }}>File</th>
                <th className="px-4 py-3 text-left font-semibold" style={{ color: 'var(--text-2)' }}>Prediction</th>
                <th className="px-4 py-3 text-left font-semibold" style={{ color: 'var(--text-2)' }}>Confidence</th>
                <th className="px-4 py-3 text-left font-semibold" style={{ color: 'var(--text-2)' }}>Status</th>
              </tr>
            </thead>
            <tbody>
              {results.map((result, idx) => {
                const backendScore = typeof result.pneumonia_confidence === 'number' ? result.pneumonia_confidence * 100 : null;
                const parsedScore = result.raw_predictions ? parseFloat(result.raw_predictions['Pneumonia/Infiltrate'] || '0') : 0;
                const pneumoniaProb = backendScore != null ? backendScore : parsedScore;
                const isPneumonia = pneumoniaProb > 15;
                
                return (
                  <tr key={idx} style={{ borderBottom: '1px solid var(--border)' }}>
                    <td className="px-4 py-3" style={{ color: 'var(--text-2)' }}>{idx + 1}</td>
                    <td className="px-4 py-3" style={{ color: 'var(--text-1)' }}>{result.filename}</td>
                    <td className="px-4 py-3" style={{ color: isPneumonia ? '#EF4444' : '#10B981', fontWeight: 600 }}>
                      {isPneumonia ? '🔴 Pneumonia Risk' : '✅ Normal'}
                    </td>
                    <td className="px-4 py-3">
                      <div className="flex items-center gap-2">
                        <div className="flex-1 w-20 h-1.5 rounded-full" style={{ background: 'var(--surface-2)' }}>
                          <div className="h-full rounded-full transition-all" 
                            style={{ 
                              width: `${Math.min(pneumoniaProb, 100)}%`, 
                              background: isPneumonia ? '#EF4444' : '#10B981'
                            }} />
                        </div>
                        <span style={{ color: 'var(--text-1)', fontWeight: 600, minWidth: '40px' }}>{pneumoniaProb.toFixed(1)}%</span>
                      </div>
                    </td>
                    <td className="px-4 py-3">
                      <span className="px-2 py-1 rounded text-xs font-semibold" style={{
                        background: isPneumonia ? 'rgba(239, 68, 68, 0.15)' : 'rgba(16, 185, 129, 0.15)',
                        color: isPneumonia ? '#EF4444' : '#10B981'
                      }}>
                        {isPneumonia ? 'ALERT' : 'CLEAR'}
                      </span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Detailed Findings - HIDDEN */}
      {/* Detailed disease breakdown hidden for cleaner view.
          Users can use Detailed Analysis tab for full results. */}

      {/* Footer note */}
      <p className="text-[11px] text-center pb-4" style={{ color: 'var(--text-3)' }}>
        For detailed Grad-CAM visualization and stages, use <span className="font-medium" style={{ color: '#10B981' }}>Detailed Analysis</span>.
      </p>
    </div>
  );
}

function SummaryCard({ label, value, color }) {
  return (
    <div className="card p-4 text-center">
      <div className="text-2xl font-bold mb-1" style={{ color }}>{value}</div>
      <div className="text-[11px]" style={{ color: 'var(--text-3)' }}>{label}</div>
    </div>
  );
}
