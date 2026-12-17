import { useRef, useState } from 'react';

export default function UploadZone({ multiple = false, files, onFilesChange, maxFiles = 1, error }) {
  const inputRef = useRef(null);
  const [dragging, setDragging] = useState(false);

  const handleDrop = (e) => {
    e.preventDefault();
    setDragging(false);
    const dropped = Array.from(e.dataTransfer.files).filter(isValid);
    addFiles(dropped);
  };

  const handleInput = (e) => {
    const selected = Array.from(e.target.files).filter(isValid);
    addFiles(selected);
    e.target.value = '';
  };

  const isValid = (f) => {
    const name = (f.name || '').toLowerCase();
    const byExt = ['.jpg', '.jpeg', '.png', '.dcm', '.dicom'].some((ext) => name.endsWith(ext));
    const byMime = ['image/jpeg', 'image/png', 'image/jpg', 'application/dicom'].includes(f.type);
    return byExt || byMime;
  };

  const addFiles = (newFiles) => {
    const combined = multiple
      ? [...(files || []), ...newFiles].slice(0, maxFiles)
      : newFiles.slice(0, 1);
    onFilesChange(combined);
  };

  const removeFile = (idx) => {
    const updated = files.filter((_, i) => i !== idx);
    onFilesChange(updated);
  };

  const isEmpty = !files || files.length === 0;

  return (
    <div className="space-y-3">
      <div
        onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={handleDrop}
        onClick={() => inputRef.current?.click()}
        className={`relative border-2 border-dashed rounded-xl p-8 text-center cursor-pointer transition-all duration-200
          ${dragging
            ? 'border-emerald-500/60 bg-emerald-500/5'
            : error
              ? 'border-red-500/40 bg-red-500/5 hover:border-red-500/60'
              : 'border-white/10 bg-white/2 hover:border-emerald-500/40 hover:bg-emerald-500/4'
          }
        `}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".jpg,.jpeg,.png,.dcm,.dicom,image/jpeg,image/png,image/jpg,application/dicom"
          multiple={multiple}
          onChange={handleInput}
          className="sr-only"
        />
        <div className="flex flex-col items-center gap-3">
          <div className={`w-12 h-12 rounded-xl flex items-center justify-center transition-colors ${
            dragging ? 'bg-emerald-500/20 text-emerald-400' : 'bg-white/5 text-gray-500'
          }`}>
            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
              <polyline points="16 16 12 12 8 16" />
              <line x1="12" y1="12" x2="12" y2="21" />
              <path d="M20.39 18.39A5 5 0 0 0 18 9h-1.26A8 8 0 1 0 3 16.3" />
            </svg>
          </div>
          <div>
            <p className="text-sm font-medium text-gray-300">
              {dragging ? 'Drop files here' : 'Drag & drop X-ray images'}
            </p>
            <p className="text-xs text-gray-600 mt-1">
              {multiple
                ? `JPG, PNG, DICOM · Up to ${maxFiles} images`
                : 'JPG, PNG, DICOM · Single image only'
              }
            </p>
          </div>
          <span className="btn-secondary text-xs py-2 px-4 pointer-events-none">
            Browse Files
          </span>
        </div>
      </div>

      {/* Error message */}
      {error && (
        <p className="text-xs text-red-400 flex items-center gap-1.5">
          <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
            <circle cx="12" cy="12" r="10" /><line x1="12" y1="8" x2="12" y2="12" /><line x1="12" y1="16" x2="12.01" y2="16" />
          </svg>
          {error}
        </p>
      )}

      {/* File list */}
      {!isEmpty && (
        <div className="space-y-1.5">
          <div className="flex items-center justify-between">
            <span className="text-xs text-gray-500">{files.length} file{files.length !== 1 ? 's' : ''} selected</span>
            {multiple && files.length < maxFiles && (
              <span className="text-xs text-gray-600">{maxFiles - files.length} more allowed</span>
            )}
          </div>
          <div className="space-y-1">
            {files.map((f, i) => (
              <div key={i} className="flex items-center gap-3 px-3 py-2 glass-card rounded-xl">
                <div className="w-8 h-8 rounded-lg bg-emerald-500/10 flex items-center justify-center flex-shrink-0">
                  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#10B981" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                    <rect x="3" y="3" width="18" height="18" rx="2" />
                    <circle cx="8.5" cy="8.5" r="1.5" />
                    <polyline points="21 15 16 10 5 21" />
                  </svg>
                </div>
                <div className="flex-1 min-w-0">
                  <p className="text-xs font-medium text-gray-300 truncate">{f.name}</p>
                  <p className="text-[10px] text-gray-600">{(f.size / 1024).toFixed(1)} KB</p>
                </div>
                <button
                  onClick={(e) => { e.stopPropagation(); removeFile(i); }}
                  className="p-1 rounded text-gray-600 hover:text-red-400 hover:bg-red-500/10 transition-all duration-150"
                >
                  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round">
                    <line x1="18" y1="6" x2="6" y2="18" /><line x1="6" y1="6" x2="18" y2="18" />
                  </svg>
                </button>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
