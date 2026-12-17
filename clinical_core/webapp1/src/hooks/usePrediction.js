export function mockFastResults(files) {
  return files.map((f) => {
    const isPneu = Math.random() > 0.55;
    return {
      filename: f.name,
      prediction: isPneu ? 'Pneumonia' : 'Normal',
      confidence: isPneu
        ? +(70 + Math.random() * 29).toFixed(1)
        : +(75 + Math.random() * 24).toFixed(1),
    };
  });
}

export function mockDetailedResult() {
  const isPneu = Math.random() > 0.5;
  const stages = ['early', 'moderate', 'severe'];
  return {
    prediction: isPneu ? 'Pneumonia' : 'Normal',
    confidence: isPneu ? +(72 + Math.random() * 27).toFixed(1) : +(78 + Math.random() * 21).toFixed(1),
    staging: isPneu ? stages[Math.floor(Math.random() * 3)] : null,
    risk: isPneu ? ['medium', 'high', 'critical'][Math.floor(Math.random() * 3)] : 'low',
    recommendation: isPneu ? ['monitor', 'urgent', 'emergency'][Math.floor(Math.random() * 3)] : 'routine',
    clinicalAction: isPneu
      ? 'Immediate consultation with pulmonologist recommended. Consider CT scan for further evaluation and confirmation.'
      : 'No immediate action required. Lungs appear clear. Schedule routine follow-up in 12 months.',
    heatmapUrl: null,
  };
}
