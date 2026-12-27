import { useState, useRef } from 'react';
import html2canvas from 'html2canvas';
import { jsPDF } from 'jspdf';
import { API_BASE_URL } from '../config/api';

const PNEUMONIA_THRESHOLD = 0.15;

function isSupportedXrayFile(file) {
  if (!file) return false;
  const name = (file.name || '').toLowerCase();
  const byExt = ['.jpg', '.jpeg', '.png', '.dcm', '.dicom'].some((ext) => name.endsWith(ext));
  const byMime = ['image/jpeg', 'image/png', 'image/jpg', 'application/dicom'].includes(file.type);
  return byExt || byMime;
}

function bandLabel(stage) {
  const s = (stage || '').toLowerCase();
  if (s.includes('early')) return 'Band 1 (0.15–0.40)';
  if (s.includes('moderate')) return 'Band 2 (0.40–0.65)';
  if (s.includes('severe')) return 'Band 3 (0.65–0.85)';
  if (s.includes('critical')) return 'Band 4 (> 0.85)';
  return 'Below threshold (< 0.15)';
}

function bandColor(stage) {
  const s = (stage || '').toLowerCase();
  if (s.includes('early')) return '#FBBF24';
  if (s.includes('moderate')) return '#FB923C';
  if (s.includes('severe')) return '#F87171';
  if (s.includes('critical')) return '#EF4444';
  return '#10B981';
}

export default function DetailedAnalysis() {
  const [step, setStep] = useState('upload'); // 'upload' | 'loading' | 'results'
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');
  const [showHeatmap, setShowHeatmap] = useState(false);

  const handleFileChange = (f) => {
    setFile(f);
    setError('');
    if (f) setPreview(URL.createObjectURL(f));
    else setPreview(null);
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
      console.log('DetailedAnalysis API Response:', data);

      // Check if image was rejected as non-chest X-ray
      if (data.status === 'rejected') {
        alert(`${data.message}\n\nPlease upload a proper chest X-ray image.`);
        setStep('upload');
        return;
      }

      if (!res.ok) {
        alert(data.detail || 'Analysis failed. Please try again.');
        setStep('upload');
        return;
      }

      // Get pneumonia probability (0-1 sigmoid output)
      const pneumoniaProb = data.pneumonia_confidence || 0;
      const isPneumonia = pneumoniaProb > PNEUMONIA_THRESHOLD;

      const transformedResult = {
        prediction: isPneumonia ? 'Above threshold' : 'Below threshold',
        confidence: pneumoniaProb,
        pneumonia_prob: pneumoniaProb,
        pneumonia_positive_confidence: typeof data.pneumonia_positive_confidence === 'number'
          ? data.pneumonia_positive_confidence
          : pneumoniaProb,
        patient_id: data.patient_id,
        raw_predictions: data.predictions, // All 15 label percentages
        all_probabilities: data.all_probabilities, // Array of all 15 sigmoid outputs
        stage: data.stage, // API heuristic band name ("Early Stage", etc.)
        heatmap: data.heatmap // Base64 encoded Grad-CAM
      };

      setResult(transformedResult);
    } catch (err) {
      console.error('Error:', err);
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
    setShowHeatmap(false);
    setStep('upload');
  };

  if (step === 'loading') return <LoadingView />;
  if (step === 'results') return (
    <ResultsView
      result={result}
      preview={preview}
      showHeatmap={showHeatmap}
      onToggleHeatmap={() => setShowHeatmap((v) => !v)}
      onBack={handleReset}
    />
  );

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

/* ─── Upload Step ─────────────────────────────────────── */
function UploadView({ file, preview, onFileChange, error, setError, onRun }) {
  const inputRef = useRef(null);
  const [dragging, setDragging] = useState(false);

  const handleDrop = (e) => {
    e.preventDefault();
    setDragging(false);
    const f = e.dataTransfer.files[0];
    if (isSupportedXrayFile(f)) {
      setError('');
      onFileChange(f);
    } else {
      setError('Only JPG, PNG, DCM, DICOM files are supported.');
    }
  };

  return (
    <div className="max-w-xl mx-auto py-4 space-y-6 slide-up">
      <div>
        <div className="flex items-center gap-2.5 mb-1">
          <div className="w-8 h-8 rounded-xl flex items-center justify-center"
            style={{ background: 'rgba(16,185,129,0.12)', color: '#10B981' }}>
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><circle cx="11" cy="11" r="8" /><path d="M21 21l-4.35-4.35" /></svg>
          </div>
          <h1 className="text-lg font-bold" style={{ color: 'var(--text-1)' }}>Detailed Analysis</h1>
        </div>
        <p className="text-sm" style={{ color: 'var(--text-3)' }}>Upload a single chest X-ray to view model scores, a Grad-CAM attention map, and the API's heuristic score band.</p>
      </div>

      {/* Drop zone or preview */}
      {!file ? (
        <div
          onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
          onDragLeave={() => setDragging(false)}
          onDrop={handleDrop}
          onClick={() => inputRef.current?.click()}
          className="rounded-2xl border-2 border-dashed p-10 text-center cursor-pointer transition-all duration-200"
          style={{
            borderColor: dragging ? '#10B981' : error ? '#F87171' : 'var(--border-2)',
            background: dragging ? 'rgba(16,185,129,0.05)' : 'var(--surface)',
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
                setError('Only JPG, PNG, DCM, DICOM files are supported.');
              }
              e.target.value = '';
            }}
            className="sr-only" />
          <div className="flex flex-col items-center gap-3">
            <div className="w-12 h-12 rounded-2xl flex items-center justify-center"
              style={{ background: dragging ? 'rgba(16,185,129,0.15)' : 'var(--surface-2)', color: dragging ? '#10B981' : 'var(--text-3)' }}>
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
              <p className="text-xs mt-0.5" style={{ color: 'var(--text-3)' }}>JPG, PNG, DCM, DICOM · Single image only</p>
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
              <p className="text-[10px]" style={{ color: 'var(--text-3)' }}>{(file.size / 1024).toFixed(0)} KB · Ready for analysis</p>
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
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><circle cx="11" cy="11" r="8" /><path d="M21 21l-4.35-4.35" /></svg>
        Run Detailed Analysis
      </button>
      <p className="text-[11px] text-center leading-relaxed px-2" style={{ color: 'var(--text-3)' }}>
        Research prototype only. Outputs are statistical model scores, not diagnoses, and must not be used for clinical decisions.
      </p>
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
        <p className="text-sm font-semibold" style={{ color: 'var(--text-1)' }}>Running model inference…</p>
        <p className="text-xs mt-1" style={{ color: 'var(--text-3)' }}>DenseNet-121 · Grad-CAM overlay</p>
      </div>
    </div>
  );
}

/* ─── Results Step ────────────────────────────────────── */
function ResultsView({ result, preview, showHeatmap, onToggleHeatmap, onBack }) {
  const reportRef = useRef(null);
  const [isGeneratingPDF, setIsGeneratingPDF] = useState(false);

  const isPneu = result?.confidence > PNEUMONIA_THRESHOLD;
  const gradcamImg = result?.heatmap
    ? (result.heatmap.startsWith('data:image') ? result.heatmap : `data:image/png;base64,${result.heatmap}`)
    : null;
  const stage = result?.stage;
  const confidence = result?.pneumonia_positive_confidence != null
    ? Number(result.pneumonia_positive_confidence) * 100
    : Number(result?.confidence || 0) * 100;

  const downloadPDF = async () => {
    const element = reportRef.current;
    if (!element) return;

    setIsGeneratingPDF(true);
    try {
      const canvas = await html2canvas(element, { scale: 2, useCORS: true, backgroundColor: '#0f172a' });
      const imgData = canvas.toDataURL('image/png');
      const pdf = new jsPDF('p', 'mm', 'a4');
      const pdfWidth = pdf.internal.pageSize.getWidth();
      const pdfHeight = (canvas.height * pdfWidth) / canvas.width;

      pdf.addImage(imgData, 'PNG', 0, 0, pdfWidth, pdfHeight);
      pdf.save('Pneumonia_Research_Prototype_Summary.pdf');
    } catch (err) {
      console.error('PDF Generation Error:', err);
      alert('Failed to generate PDF. Please try again.');
    } finally {
      setIsGeneratingPDF(false);
    }
  };

  return (
    <div className="max-w-4xl mx-auto py-4 space-y-5 slide-up" ref={reportRef}>
      {/* Header */}
      <div className="flex items-center justify-between flex-wrap gap-3" data-html2canvas-ignore="true">
        <div>
          <h2 className="text-lg font-bold" style={{ color: 'var(--text-1)' }}>Detailed Results</h2>
          <p className="text-xs mt-0.5" style={{ color: 'var(--text-3)' }}>Single-image model output · DenseNet-121 · Research prototype</p>
        </div>
        <div className="flex gap-3">
          {result && (
            <button
              onClick={downloadPDF}
              disabled={isGeneratingPDF}
              className="flex items-center justify-center gap-2 text-xs font-semibold px-4 py-2 rounded-lg transition-all"
              style={{ background: 'rgba(59,130,246,0.1)', color: '#3B82F6', border: '1px solid rgba(59,130,246,0.2)' }}
            >
              {isGeneratingPDF ? (
                <span className="flex items-center gap-2">
                  <div className="w-3 h-3 rounded-full border border-t-transparent border-blue-400 spin" style={{ animationDuration: '0.7s'}} />
                  Generating...
                </span>
              ) : (
                <span className="flex items-center gap-2">
                  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path><polyline points="7 10 12 15 17 10"></polyline><line x1="12" y1="15" x2="12" y2="3"></line></svg>
                  Download PDF Summary
                </span>
              )}
            </button>
          )}
          <button onClick={onBack} className="text-xs py-2 px-3 rounded-lg transition-all" style={{ background: 'var(--surface)', border: '1px solid var(--border)', color: 'var(--text-2)' }}>
            ← New Analysis
          </button>
        </div>
      </div>

      {/* Research-only banner */}
      <div className="p-3.5 rounded-xl flex items-start gap-2.5 fade-in" style={{ background: 'rgba(245,158,11,0.08)', border: '1px solid rgba(245,158,11,0.25)' }}>
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#F59E0B" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" className="shrink-0 mt-0.5">
          <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z" />
          <line x1="12" y1="9" x2="12" y2="13" />
          <line x1="12" y1="17" x2="12.01" y2="17" />
        </svg>
        <p className="text-[11px] leading-relaxed" style={{ color: 'var(--text-2)' }}>
          <strong style={{ color: '#F59E0B' }}>Research prototype — not a medical device.</strong>{' '}
          Scores below are statistical model outputs from DenseNet-121. They are not diagnoses, are not clinically validated, and must not be used for clinical decisions.
        </p>
      </div>

      <div className="grid lg:grid-cols-2 gap-5 items-start">
        {/* Left: X-ray viewer and info */}
        <div className="space-y-4">
          <div className="card overflow-hidden">
            <div className="flex items-center justify-between px-4 py-3" style={{ borderBottom: '1px solid var(--border)' }}>
              <div>
                <p className="text-xs font-semibold" style={{ color: 'var(--text-1)' }}>X-Ray Viewer</p>
                <p className="text-[10px]" style={{ color: 'var(--text-3)' }}>{showHeatmap ? 'Grad-CAM attention overlay' : 'Original image'}</p>
              </div>
              <button
                onClick={onToggleHeatmap}
                disabled={!gradcamImg}
                className="text-xs font-medium px-3 py-1.5 rounded-lg border transition-all duration-200 disabled:opacity-50"
                style={showHeatmap
                  ? { background: 'rgba(251,146,60,0.15)', color: '#FB923C', borderColor: 'rgba(251,146,60,0.3)' }
                  : { background: 'var(--surface)', color: 'var(--text-2)', borderColor: 'var(--border)' }}
              >
                {showHeatmap ? 'Hide Grad-CAM' : gradcamImg ? 'Show Grad-CAM' : 'No Heatmap'}
              </button>
            </div>
            <div className="relative bg-black" style={{ minHeight: '280px' }}>
              {preview ? (
                <div className="relative w-full h-full flex items-center justify-center" style={{ minHeight: '280px' }}>
                  <img
                    src={(showHeatmap && gradcamImg) ? gradcamImg : preview}
                    alt={(showHeatmap && gradcamImg) ? 'Grad-CAM attention overlay' : 'X-ray'}
                    className="w-full h-full object-contain"
                    style={{ maxHeight: '340px' }}
                  />
                </div>
              ) : (
                <div className="flex items-center justify-center h-[280px]">
                  <p className="text-xs" style={{ color: 'var(--text-3)' }}>No image</p>
                </div>
              )}
            </div>
            {showHeatmap && gradcamImg && (
              <div className="px-4 py-3" style={{ borderTop: '1px solid var(--border)' }}>
                <p className="text-[10px] mb-1.5" style={{ color: 'var(--text-3)' }}>Approximate activation intensity (red = higher influence on the pneumonia score)</p>
                <div className="flex items-center gap-2">
                  <span className="text-[10px]" style={{ color: 'var(--text-3)' }}>Low</span>
                  <div className="flex-1 h-1.5 rounded-full" style={{ background: 'linear-gradient(to right, #3B82F6, #FBBF24, #EF4444)' }} />
                  <span className="text-[10px]" style={{ color: 'var(--text-3)' }}>High</span>
                </div>
              </div>
            )}
          </div>

          {/* Technical Metadata */}
          <div className="card p-5 fade-in">
            <p className="text-[10px] font-semibold uppercase tracking-[0.1em] mb-4" style={{ color: 'var(--text-3)' }}>Analysis Metadata</p>
            <div className="space-y-3">
              <div className="flex justify-between items-center pb-3" style={{ borderBottom: '1px solid var(--border)' }}>
                <span className="text-xs" style={{ color: 'var(--text-2)' }}>Model Architecture</span>
                <span className="text-xs font-semibold" style={{ color: 'var(--text-1)' }}>DenseNet-121</span>
              </div>
              <div className="flex justify-between items-center pb-3" style={{ borderBottom: '1px solid var(--border)' }}>
                <span className="text-xs" style={{ color: 'var(--text-2)' }}>Request label</span>
                <span className="text-xs font-semibold" style={{ color: 'var(--text-1)' }}>{result?.patient_id || 'N/A'}</span>
              </div>
              <div className="flex justify-between items-center pb-3" style={{ borderBottom: '1px solid var(--border)' }}>
                <span className="text-xs" style={{ color: 'var(--text-2)' }}>Preprocessing</span>
                <span className="text-xs font-semibold" style={{ color: 'var(--text-1)' }}>224x224 RGB Normalization</span>
              </div>
              <div className="flex justify-between items-center">
                <span className="text-xs" style={{ color: 'var(--text-2)' }}>Pneumonia label score</span>
                <span className="text-xs font-semibold" style={{ color: 'var(--text-1)' }}>{confidence?.toFixed(1)}%</span>
              </div>
            </div>
          </div>
        </div>

        {/* Right: Prediction details */}
        <div className="space-y-3">
          {/* Main output */}
          <div className="card p-5" style={{ borderColor: isPneu ? 'rgba(248,113,113,0.25)' : 'rgba(16,185,129,0.25)', borderWidth: '2px' }}>
            <div className="flex items-start justify-between mb-4">
              <div>
                <p className="text-[10px] font-semibold uppercase tracking-[0.1em] mb-1" style={{ color: 'var(--text-3)' }}>Pneumonia/Infiltrate label (threshold 0.15)</p>
                <p className="text-2xl font-bold" style={{ color: isPneu ? '#EF4444' : '#10B981' }}>{result.prediction}</p>
              </div>
              <div className="px-3 py-1 rounded-full text-xs font-semibold" style={{
                background: isPneu ? 'rgba(239, 68, 68, 0.15)' : 'rgba(16, 185, 129, 0.15)',
                color: isPneu ? '#EF4444' : '#10B981'
              }}>
                {isPneu ? '≥ 0.15' : '< 0.15'}
              </div>
            </div>
            <div>
              <div className="flex justify-between mb-1.5">
                <span className="text-[11px]" style={{ color: 'var(--text-3)' }}>Pneumonia sigmoid score</span>
                <span className="text-[11px] font-semibold" style={{ color: isPneu ? '#EF4444' : '#10B981' }}>
                  {confidence?.toFixed(1)}%
                </span>
              </div>
              <div className="h-2 rounded-full overflow-hidden" style={{ background: 'var(--surface-2)' }}>
                <div className="h-full rounded-full transition-all duration-700"
                  style={{
                    width: `${Math.min(confidence, 100)}%`,
                    background: isPneu
                      ? 'linear-gradient(to right, #DC2626, #EF4444)'
                      : 'linear-gradient(to right, #059669, #10B981)',
                  }} />
              </div>
            </div>
          </div>

          {/* All 15 label scores */}
          {result.raw_predictions && (
            <div className="card p-4 fade-in">
              <p className="text-[10px] font-semibold uppercase tracking-[0.1em] mb-1" style={{ color: 'var(--text-3)' }}>All 15 Label Scores</p>
              <p className="text-[10px] mb-3" style={{ color: 'var(--text-3)' }}>Independent sigmoid outputs (0–100%); not calibrated probabilities.</p>
              <div className="space-y-2 max-h-[300px] overflow-y-auto">
                {Object.entries(result.raw_predictions).map(([disease, prob], i) => {
                  const pctNum = parseFloat(prob);
                  return (
                    <div key={i}>
                      <div className="flex justify-between items-center mb-0.5">
                        <span className="text-xs font-medium" style={{ color: 'var(--text-1)' }}>{disease}</span>
                        <span className="text-xs font-semibold" style={{ color: pctNum > 50 ? '#EF4444' : pctNum > 25 ? '#FB923C' : '#3B82F6' }}>{prob}</span>
                      </div>
                      <div className="h-1.5 rounded-full overflow-hidden" style={{ background: 'var(--surface-2)' }}>
                        <div className="h-full rounded-full transition-all" style={{
                          width: prob,
                          background: pctNum > 50 ? '#EF4444' : pctNum > 25 ? '#FB923C' : '#3B82F6'
                        }} />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* Probability band */}
          {stage && (
            <div className="card p-4 fade-in">
              <p className="text-[10px] font-semibold uppercase tracking-[0.1em] mb-2" style={{ color: 'var(--text-3)' }}>API Probability Band (heuristic)</p>
              <p className="text-sm font-bold" style={{ color: bandColor(stage) }}>{bandLabel(stage)}</p>
              <p className="text-[10px] mt-1.5 leading-relaxed" style={{ color: 'var(--text-3)' }}>
                Display heuristic derived from the pneumonia score by the API. Not clinical staging and not a measure of disease progression.
              </p>
            </div>
          )}
        </div>
      </div>

      {/* Heuristic score bands */}
      {stage && (
        <div className="card p-5 fade-in">
          <div className="flex items-center gap-3 mb-3">
            <div className="w-8 h-8 rounded-lg flex items-center justify-center" style={{ background: 'rgba(99,102,241,0.15)', color: '#818CF8' }}>
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M3 3v18h18"/><path d="M18 17V9"/><path d="M13 17V5"/><path d="M8 17v-3"/></svg>
            </div>
            <h3 className="text-sm font-bold" style={{ color: 'var(--text-1)' }}>Heuristic Score Bands (not clinical staging)</h3>
          </div>
          <div className="space-y-2">
            <BandItem title="Below threshold" range="score < 0.15" active={!!stage?.toLowerCase().includes('no pneumonia')} />
            <BandItem title="Band 1" range="0.15 ≤ score < 0.40" active={!!stage?.toLowerCase().includes('early')} />
            <BandItem title="Band 2" range="0.40 ≤ score < 0.65" active={!!stage?.toLowerCase().includes('moderate')} />
            <BandItem title="Band 3" range="0.65 ≤ score < 0.85" active={!!stage?.toLowerCase().includes('severe')} />
            <BandItem title="Band 4" range="score ≥ 0.85" active={!!stage?.toLowerCase().includes('critical')} />
          </div>
          <p className="text-[11px] mt-3 leading-relaxed" style={{ color: 'var(--text-3)' }}>
            The public API uses these bins only to label the demo output. They do not describe severity, progression, or a clinical stage.
          </p>
        </div>
      )}

      {/* Research note */}
      <div className="card p-4 fade-in rounded-xl" style={{ background: 'rgba(245,158,11,0.05)', borderColor: 'rgba(245,158,11,0.25)', borderWidth: '1px' }}>
        <p className="text-[10px] font-semibold uppercase tracking-[0.1em] mb-2" style={{ color: 'var(--text-3)' }}>Research Note</p>
        <p className="text-xs leading-relaxed" style={{ color: 'var(--text-2)' }}>
          {isPneu
            ? 'The pneumonia label score is at or above the 0.15 demo threshold. This is a statistical model output, not a diagnosis, and must not be used for clinical decisions.'
            : 'The pneumonia label score is below the 0.15 demo threshold. A low score does not rule out disease; this output must not be used for clinical decisions.'}
        </p>
      </div>
    </div>
  );
}

function BandItem({ title, range, active }) {
  return (
    <div className="p-3 rounded-xl border flex items-center gap-4 transition-all duration-300"
      style={{
        background: active ? 'rgba(248,113,113,0.1)' : 'var(--surface-2)',
        borderColor: active ? 'rgba(248,113,113,0.3)' : 'var(--border)'
      }}>
      <div className="w-2 h-2 rounded-full flex-shrink-0" style={{ background: active ? '#F87171' : 'var(--border-2)' }} />
      <div className="flex-1">
        <p className="text-xs font-semibold" style={{ color: active ? '#F87171' : 'var(--text-1)' }}>
          {title} {active && <span className="text-[10px] font-normal opacity-80">(current band)</span>}
        </p>
        <p className="text-[11px] mt-0.5" style={{ color: 'var(--text-3)' }}>{range}</p>
      </div>
    </div>
  );
}
