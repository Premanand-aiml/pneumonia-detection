// API Configuration - dynamically detect environment
const isDevelopment = window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1';
export const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || (isDevelopment
  ? 'http://localhost:8000'
  : window.location.origin);

// 15 Disease Labels - Exact order from training (main.py)
export const DISEASE_LABELS = [
  'Pneumonia/Infiltrate',        // Index 0
  'Aortic enlargement',           // Index 1
  'Cardiomegaly',                 // Index 2
  'Cardiomediastinal Border',     // Index 3
  'SubQ emphysema',               // Index 4
  'Fracture',                     // Index 5
  'Tuberculosis',                 // Index 6
  'Hiatal Hernia',                // Index 7
  'ILD',                          // Index 8
  'Pneumothorax',                 // Index 9
  'Pleural Effusion',             // Index 10
  'Atelectasis',                  // Index 11
  'No Finding',                   // Index 12
  'Other lesion',                 // Index 13
  'Mediastinal Shift'             // Index 14
];

// Project-reported figures shown on the home screen (from the API startup log / earlier project report).
// Paper-reported held-out results (94.75% sensitivity, 83.11% specificity, 0.8343 F1 at threshold 0.30)
// are cited separately in the UI and README; they have not been independently reproduced here.
export const MODEL_METRICS = {
  recall: '96.67%',
  precision: '81.78%',
  architecture: 'DenseNet-121',
  latency: '1.2s',
  trainingDataset: 'VinBigData + Paul Mooney CXR',
};

// Pneumonia-specific thresholds
export const PNEUMONIA_THRESHOLD = 0.15;
export const STANDARD_THRESHOLD = 0.5;

// Disease colors for visualization
export const DISEASE_COLORS = {
  'Pneumonia/Infiltrate': '#EF4444',
  'Aortic enlargement': '#F97316',
  'Cardiomegaly': '#EAB308',
  'Cardiomediastinal Border': '#84CC16',
  'SubQ emphysema': '#22C55E',
  'Fracture': '#10B981',
  'Tuberculosis': '#06B6D4',
  'Hiatal Hernia': '#0EA5E9',
  'ILD': '#3B82F6',
  'Pneumothorax': '#6366F1',
  'Pleural Effusion': '#8B5CF6',
  'Atelectasis': '#D946EF',
  'No Finding': '#EC4899',
  'Other lesion': '#F43F5E',
  'Mediastinal Shift': '#14B8A6',
};

// Disease icons/emojis
export const DISEASE_ICONS = {
  'Pneumonia/Infiltrate': '🫁',
  'Aortic enlargement': '❤️',
  'Cardiomegaly': '💓',
  'Cardiomediastinal Border': '🔲',
  'SubQ emphysema': '💨',
  'Fracture': '🦴',
  'Tuberculosis': '🔬',
  'Hiatal Hernia': '🙁',
  'ILD': '🧬',
  'Pneumothorax': '💨',
  'Pleural Effusion': '💧',
  'Atelectasis': '🔻',
  'No Finding': '✅',
  'Other lesion': '❓',
  'Mediastinal Shift': '↔️',
};
