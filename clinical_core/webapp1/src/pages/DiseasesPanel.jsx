import { useState, useRef } from 'react';
import { DISEASE_LABELS } from '../config/api';
import { API_BASE_URL } from '../config/api';

function bandLabel(stage) {
  const s = (stage || '').toLowerCase();
  if (s.includes('early')) return 'API probability band: 0.15–0.40 (heuristic)';
  if (s.includes('moderate')) return 'API probability band: 0.40–0.65 (heuristic)';
  if (s.includes('severe')) return 'API probability band: 0.65–0.85 (heuristic)';
  if (s.includes('critical')) return 'API probability band: ≥ 0.85 (heuristic)';
  return 'API probability band: below threshold (< 0.15)';
}

function isSupportedXrayFile(file) {
  if (!file) return false;
  const name = (file.name || '').toLowerCase();
  const byExt = ['.jpg', '.jpeg', '.png', '.dcm', '.dicom'].some((ext) => name.endsWith(ext));
  const byMime = ['image/jpeg', 'image/png', 'image/jpg', 'application/dicom'].includes(file.type);
  return byExt || byMime;
}

export default function DiseasesPanel({ onBack }) {
  const [step, setStep] = useState('intro'); // 'intro' | 'upload' | 'loading' | 'results'
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');

  const handleFileChange = (f) => {
    setFile(f);
    setError('');
    if (f) setPreview(URL.createObjectURL(f));
    else setPreview(null);
  };

  const handleStartAnalysis = () => {
    setStep('upload');
  };

  const handleRun = async () => {
    if (!file) { setError('Please upload an X-ray image.'); return; }
    setError('');
    setStep('loading');
    
    const fd = new FormData();
    fd.append('file', file);
    try {
      const res = await fetch(`${API_BASE_URL}/predict_dicom`, { method: 'POST', body: fd });
      const data = await res.json();
      console.log('🔵 DiseasesPanel API Response:', data);
      
      // Check if image was rejected as non-chest X-ray
      if (data.status === 'rejected') {
        alert(`Image Rejected: ${data.message}\n\nReason: ${data.reason || 'Does not appear to be a chest X-ray'}\n\nPlease upload a proper chest radiograph.`);
        setStep('upload');
        return;
      }
      
      if (!res.ok) {
        alert(data.detail || 'Analysis failed. Please try again.');
        setStep('upload');
        return;
      }
      
      const transformedResult = {
        patient_id: data.patient_id,
        raw_predictions: data.predictions, // All 15 diseases
        pneumonia_confidence: typeof data.pneumonia_positive_confidence === 'number'
          ? data.pneumonia_positive_confidence
          : data.pneumonia_confidence,
        stage: data.stage
      };
      
      console.log('✅ Transformed result:', transformedResult);
      setResult(transformedResult);
    } catch (err) {
      console.error('❌ Error:', err);
      alert('Analysis failed. Please try again.');
      setStep('upload');
      return;
    }
    setStep('results');
  };

  const handleReset = () => {
    setFile(null);
    setPreview(null);
    setResult(null);
    setError('');
    setStep('intro');
  };

  if (step === 'intro') return <IntroView onStart={handleStartAnalysis} onBack={onBack} />;
  if (step === 'loading') return <LoadingView />;
  if (step === 'results') return <ResultsView result={result} preview={preview} onBack={handleReset} />;

  return (
    <UploadView
      file={file}
      preview={preview}
      onFileChange={handleFileChange}
      error={error}
      setError={setError}
      onRun={handleRun}
    />
  );
}

function IntroView({ onStart, onBack }) {
  return (
    <div className="max-w-4xl mx-auto py-4 space-y-6">
      {/* Header */}
      <div className="slide-up text-center pt-6">
        <div className="inline-flex items-center gap-2 px-3 py-1.5 rounded-full mb-6 text-xs font-medium"
          style={{ background: 'rgba(59,130,246,0.1)', border: '1px solid rgba(59,130,246,0.2)', color: '#3B82F6' }}>
          <span className="w-1.5 h-1.5 rounded-full bg-blue-400" />
          15-Label Panel
        </div>
        <h1 className="text-3xl sm:text-4xl font-bold tracking-tight mb-3" style={{ color: 'var(--text-1)' }}>
          📋 15 Chest X-Ray Output Labels
        </h1>
        <p className="text-sm leading-relaxed max-w-md mx-auto" style={{ color: 'var(--text-3)' }}>
          The model returns an independent sigmoid score for each of 15 chest X-ray labels from a single image.
        </p>
      </div>

      {/* Diseases Grid */}
      <div className="slide-up grid sm:grid-cols-2 lg:grid-cols-3 gap-3">
        {DISEASE_LABELS.map((disease, idx) => (
          <DiseaseCard key={idx} disease={disease} index={idx} />
        ))}
      </div>

      {/* Info Section */}
      <div className="slide-up card p-4" style={{ background: 'rgba(59,130,246,0.05)', border: '1px solid rgba(59,130,246,0.15)' }}>
        <p className="text-sm leading-relaxed" style={{ color: 'var(--text-2)' }}>
          <span className="font-semibold" style={{ color: 'var(--text-1)' }}>📚 About the 15-label output:</span>{' '}
          Upload a chest X-ray to view the model's raw sigmoid score for each of the 15 labels (0–100%).
          These are statistical model outputs, not calibrated probabilities or medical diagnoses.
        </p>
      </div>

      {/* Action Buttons */}
      <div className="slide-up flex gap-3 justify-center pb-4">
        <button
          onClick={onStart}
          className="px-6 py-2 rounded-lg font-medium text-sm transition-all"
          style={{
            background: '#3B82F6',
            color: '#fff',
            border: 'none',
          }}
          onMouseEnter={(e) => e.currentTarget.style.opacity = '0.9'}
          onMouseLeave={(e) => e.currentTarget.style.opacity = '1'}
        >
          Start Analysis →
        </button>
        <button
          onClick={onBack}
          className="px-6 py-2 rounded-lg font-medium text-sm transition-all"
          style={{
            background: 'var(--surface)',
            color: 'var(--text-2)',
            border: '1px solid var(--border)',
          }}
          onMouseEnter={(e) => e.currentTarget.style.background = 'var(--surface-2)'}
          onMouseLeave={(e) => e.currentTarget.style.background = 'var(--surface)'}
        >
          ← Back
        </button>
      </div>
    </div>
  );
}

function DiseaseCard({ disease, index }) {
  const colors = [
    '#EF4444', '#F97316', '#EAB308', '#84CC16', '#22C55E',
    '#10B981', '#06B6D4', '#0EA5E9', '#3B82F6', '#6366F1',
    '#8B5CF6', '#D946EF', '#EC4899', '#F43F5E', '#14B8A6'
  ];
  const color = colors[index % colors.length];

  return (
    <div
      className="card p-4 text-center transition-all duration-200"
      style={{ borderColor: 'var(--border)' }}
      onMouseEnter={(e) => {
        e.currentTarget.style.borderColor = color + '80';
        e.currentTarget.style.background = color + '08';
      }}
      onMouseLeave={(e) => {
        e.currentTarget.style.borderColor = 'var(--border)';
        e.currentTarget.style.background = 'transparent';
      }}
    >
      <h3 className="text-sm font-semibold mb-2" style={{ color: 'var(--text-1)' }}>
        {disease}
      </h3>
      <div className="text-[10px] px-2 py-1 rounded-full inline-block" style={{ background: color + '20', color }}>
        #{index + 1}
      </div>
    </div>
  );
}

function UploadView({ file, preview, onFileChange, error, setError, onRun }) {
  const inputRef = useRef(null);
  const [dragging, setDragging] = useState(false);

  const handleDrop = (e) => {
    e.preventDefault();
    setDragging(false);
    const f = e.dataTransfer.files[0];
    if (isSupportedXrayFile(f)) onFileChange(f);
    else setError('Only JPG, PNG, DCM, DICOM allowed');
  };

  return (
    <div className="max-w-2xl mx-auto py-4 space-y-6 slide-up">
      <div>
        <div className="flex items-center gap-2.5 mb-1">
          <div className="w-8 h-8 rounded-xl flex items-center justify-center"
            style={{ background: 'rgba(59,130,246,0.12)', color: '#3B82F6' }}>
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><polyline points="16 16 12 12 8 16" /><line x1="12" y1="12" x2="12" y2="21" /></svg>
          </div>
          <h1 className="text-lg font-bold" style={{ color: 'var(--text-1)' }}>15-Label Panel Analysis</h1>
        </div>
        <p className="text-sm" style={{ color: 'var(--text-3)' }}>Upload a chest X-ray to view model scores for all 15 labels</p>
      </div>

      {!file ? (
        <div
          onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
          onDragLeave={() => setDragging(false)}
          onDrop={handleDrop}
          onClick={() => inputRef.current?.click()}
          className="rounded-2xl border-2 border-dashed p-10 text-center cursor-pointer transition-all duration-200"
          style={{
            borderColor: dragging ? '#3B82F6' : error ? '#F87171' : 'var(--border-2)',
            background: dragging ? 'rgba(59,130,246,0.05)' : 'var(--surface)',
          }}
        >
          <input ref={inputRef} type="file" accept=".jpg,.jpeg,.png,.dcm,.dicom,image/jpeg,image/png,application/dicom"
            onChange={(e) => {
              const selected = e.target.files[0];
              if (!selected) return;
              if (isSupportedXrayFile(selected)) {
                setError('');
                onFileChange(selected);
              } else {
                setError('Only JPG, PNG, DCM, DICOM allowed');
              }
              e.target.value = '';
            }}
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
                {dragging ? 'Drop here' : 'Drag & drop an X-ray'}
              </p>
              <p className="text-xs mt-0.5" style={{ color: 'var(--text-3)' }}>JPG, PNG, DCM, DICOM</p>
            </div>
            <span className="btn-ghost text-xs py-2 px-4 pointer-events-none">Browse Files</span>
          </div>
        </div>
      ) : (
        <div className="card overflow-hidden fade-in">
          <div className="relative bg-black aspect-video flex items-center justify-center">
            <img src={preview} alt="X-ray" className="max-h-[240px] object-contain" />
          </div>
          <div className="flex items-center gap-3 px-4 py-3" style={{ borderTop: '1px solid var(--border)' }}>
            <div className="flex-1 min-w-0">
              <p className="text-xs font-medium truncate" style={{ color: 'var(--text-1)' }}>{file.name}</p>
              <p className="text-[10px]" style={{ color: 'var(--text-3)' }}>{(file.size / 1024).toFixed(0)} KB · Ready</p>
            </div>
            <button onClick={() => onFileChange(null)} className="text-xs px-2 py-1 rounded-lg"
              style={{ background: 'rgba(248,113,113,0.12)', color: '#F87171' }}>
              Remove
            </button>
          </div>
        </div>
      )}

      {error && (
        <p className="text-xs flex items-center gap-1.5 text-red-400">
          <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round"><circle cx="12" cy="12" r="10" /><line x1="12" y1="8" x2="12" y2="12" /><line x1="12" y1="16" x2="12.01" y2="16" /></svg>
          {error}
        </p>
      )}

      <button onClick={onRun} disabled={!file} className="btn-green w-full justify-center py-3 text-sm">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>
        Score All 15 Labels
      </button>
    </div>
  );
}

function LoadingView() {
  return (
    <div className="flex flex-col items-center justify-center min-h-[50vh] gap-5 fade-in">
      <div className="relative w-14 h-14">
        <div className="absolute inset-0 rounded-full" style={{ border: '2px solid var(--border)' }} />
        <div className="absolute inset-0 rounded-full border-2 border-transparent border-t-blue-400 spin" />
        <div className="absolute inset-2 rounded-full border border-transparent border-t-blue-400/40 spin" style={{ animationDuration: '0.7s' }} />
      </div>
      <div className="text-center">
        <p className="text-sm font-semibold" style={{ color: 'var(--text-1)' }}>Scoring 15 labels…</p>
        <p className="text-xs mt-1" style={{ color: 'var(--text-3)' }}>DenseNet-121 · 15 independent sigmoid outputs</p>
      </div>
    </div>
  );
}

function ResultsView({ result, preview, onBack }) {
  if (!result) {
    return (
      <div className="max-w-4xl mx-auto py-4 text-center">
        <p style={{ color: 'var(--text-2)' }}>No results to display</p>
        <button onClick={onBack} className="mt-4 px-4 py-2 rounded-lg" style={{ background: 'var(--surface)', border: '1px solid var(--border)' }}>
          Go Back
        </button>
      </div>
    );
  }

  return (
    <div className="max-w-5xl mx-auto py-4 space-y-5 slide-up">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-lg font-bold" style={{ color: 'var(--text-1)' }}>All 15 Label Scores</h2>
          <p className="text-xs mt-0.5" style={{ color: 'var(--text-3)' }}>Research prototype output · raw sigmoid scores</p>
        </div>
        <button onClick={onBack} className="text-xs py-2 px-3 rounded-lg transition-all" style={{ background: 'var(--surface)', border: '1px solid var(--border)', color: 'var(--text-2)' }}>
          ← New Analysis
        </button>
      </div>

      {/* X-ray Preview */}
      {preview && (
        <div className="card overflow-hidden">
          <div className="relative bg-black aspect-video flex items-center justify-center">
            <img src={preview} alt="X-ray" className="max-h-[300px] object-contain" />
          </div>
        </div>
      )}

      {/* Diseases Grid */}
      <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-3">
        {result.raw_predictions && Object.entries(result.raw_predictions).map(([disease, prob], idx) => {
          const pctNum = parseFloat(prob);
          const colors = [
            '#EF4444', '#F97316', '#EAB308', '#84CC16', '#22C55E',
            '#10B981', '#06B6D4', '#0EA5E9', '#3B82F6', '#6366F1',
            '#8B5CF6', '#D946EF', '#EC4899', '#F43F5E', '#14B8A6'
          ];
          const color = colors[idx % colors.length];
          
          return (
            <div key={idx} className="card p-4">
              <div className="flex justify-between items-center mb-3">
                <h4 className="text-sm font-bold" style={{ color: 'var(--text-1)' }}>{disease}</h4>
                <span className="text-xs font-bold" style={{ color: pctNum > 50 ? '#EF4444' : pctNum > 25 ? '#FB923C' : '#3B82F6' }}>{prob}</span>
              </div>
              <div className="h-2 rounded-full overflow-hidden" style={{ background: 'var(--surface-2)' }}>
                <div className="h-full rounded-full transition-all" 
                  style={{ 
                    width: prob,
                    background: color
                  }} />
              </div>
              {pctNum > 15 && (
                <p className="text-[10px] mt-2" style={{ color: 'var(--text-3)' }}>
                  {pctNum > 50 ? 'High score' : pctNum > 25 ? 'Medium score' : 'Low score'}
                </p>
              )}
            </div>
          );
        })}
      </div>

      {/* Summary */}
      {result.pneumonia_confidence && (
        <div className="card p-4" style={{ background: result.pneumonia_confidence > 0.15 ? 'rgba(239, 68, 68, 0.05)' : 'rgba(16, 185, 129, 0.05)', border: `1px solid ${result.pneumonia_confidence > 0.15 ? 'rgba(239, 68, 68, 0.25)' : 'rgba(16, 185, 129, 0.25)'}` }}>
          <p className="text-xs font-semibold mb-2" style={{ color: 'var(--text-3)' }}>Pneumonia/Infiltrate label (demo threshold 0.15)</p>
          <div className="flex items-center justify-between">
            <div>
              <p className="text-lg font-bold" style={{ color: result.pneumonia_confidence > 0.15 ? '#EF4444' : '#10B981' }}>
                {result.pneumonia_confidence > 0.15 ? 'Above threshold' : 'Below threshold'}
              </p>
              <p className="text-xs mt-1" style={{ color: 'var(--text-3)' }}>{bandLabel(result.stage)}</p>
            </div>
            <div className="text-right">
              <p className="text-2xl font-bold" style={{ color: result.pneumonia_confidence > 0.15 ? '#EF4444' : '#10B981' }}>
                {(result.pneumonia_confidence * 100).toFixed(1)}%
              </p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
