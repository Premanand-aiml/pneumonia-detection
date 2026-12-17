# 🎤 PRESENTATION OUTLINE - FINAL DEFENSE

**Time Allocation:** 15 minutes presentation + 5 minutes Q&A

---

## SLIDE 1: TITLE SLIDE (30 seconds)

```
┌─────────────────────────────────────────┐
│   PNEUMONIA DETECTION FROM CHEST X-RAYS │
│         Using Deep Learning AI          │
│                                         │
│ Team: Premanand, Shreedhar, Kalpesh   │
│                Vishal                  │
│                                         │
│ Vishwakarma Institute of Technology    │
│          April 15, 2026                │
└─────────────────────────────────────────┘

SPEAKER NOTES:
"Good morning. We are here to present our capstone project on automated 
pneumonia detection using deep learning. This system achieves clinical-grade 
accuracy for diagnosing lung infections from X-rays."
```

---

## SLIDE 2: THE PROBLEM (1 minute)

```
┌──────────────────────────────────────────┐
│         THE PROBLEM WE'RE SOLVING       │
├──────────────────────────────────────────┤
│                                          │
│  • Pneumonia = 50,000 deaths/year        │
│  • Diagnosis relies on chest X-rays      │
│  • Few radiologists available            │
│  • Delayed diagnosis ⟹ +1-7% mortality  │
│                                          │
│  Current bottleneck:                     │
│  Patient → Wait hours for radiologist    │
│           → Radiologist fatigue errors   │
│           → Maybe missed diagnosis       │
│           → Patient at risk              │
│                                          │
└──────────────────────────────────────────┘

SPEAKER NOTES:
"Pneumonia is a serious global health problem. While it's treatable with 
antibiotics, delayed diagnosis significantly increases mortality. The challenge 
is that radiologists are limited in number and can experience fatigue, leading 
to potential diagnostic errors. Our goal was to create an AI system that 
provides instant preliminary diagnosis to reduce time-to-treatment."
```

---

## SLIDE 3: OUR SOLUTION (1 minute)

```
┌──────────────────────────────────────────┐
│        OUR AI SOLUTION FLOW              │
├──────────────────────────────────────────┤
│                                          │
│  Patient uploads X-ray image             │
│        ↓                                 │
│  [CLIP Validator]                        │
│  Is this a chest X-ray?                  │
│    ├─ NO → Show error                    │
│    └─ YES ↓                              │
│  [DenseNet-121 Model]                    │
│  Analyze 15 diseases                     │
│        ↓                                 │
│  [Results Display]                       │
│  • Disease probabilities                 │
│  • Heatmap showing location              │
│  • Export report                         │
│        ↓                                 │
│  Radiologist reviews & confirms          │
│        ↓                                 │
│  Patient gets diagnosis + treatment      │
│                                          │
└──────────────────────────────────────────┘

SPEAKER NOTES:
"Our solution is a complete end-to-end system. First, we validate that the 
uploaded image is actually a chest X-ray using a CLIP model. Then, our 
DenseNet deep learning model analyzes the image and predicts 15 different 
diseases. We provide both the predictions and a heatmap showing which regions 
of the X-ray are important. Finally, the radiologist reviews the AI's 
prediction before confirming the diagnosis. This AI-radiologist partnership 
provides the best of both worlds: speed and accuracy."
```

---

## SLIDE 4: DATASET & APPROACH (1.5 minutes)

```
┌──────────────────────────────────────────┐
│     DATASET & TRAINING APPROACH          │
├──────────────────────────────────────────┤
│                                          │
│  Training Dataset:                       │
│  ┌────────────────────────────────────┐  │
│  │ VinBigData: 15,000 images         │  │
│  │   (Vietnam, diverse hospitals)     │  │
│  │ Paul Mooney: 5,216 images         │  │
│  │   (USA, standardized quality)      │  │
│  │ TOTAL: 20,216 images              │  │
│  └────────────────────────────────────┘  │
│                                          │
│  Test Set: 3,000 independent images    │
│  (Never seen during training)           │
│                                          │
│  Class Distribution:                    │
│  ✓ 33.3% pneumonia cases               │
│  ✓ 66.7% normal/other diseases         │
│  ✓ Multi-label (multiple diseases/img)  │
│                                          │
│  Model Architecture:                    │
│  • DenseNet-121 (7.98M parameters)     │
│  • Transfer learning from ImageNet     │
│  • Fine-tuned on X-ray specific data   │
│  • 15 disease classifier               │
│  • Real-time inference (452ms)         │
│                                          │
└──────────────────────────────────────────┘

SPEAKER NOTES:
"We combined two publicly available datasets for training. VinBigData provides 
diversity - images from different hospitals with different equipment and 
patient populations. Paul Mooney provides high-quality standardized images. 
Together, they give us a robust training set representing real-world variations.

We used DenseNet-121 as our base architecture because it's proven for medical 
imaging and efficient with parameters. We leveraged transfer learning from 
ImageNet pre-training, which saved us hundreds of GPU hours and improved 
accuracy significantly. The final model classifies 15 different diseases 
simultaneously."
```

---

## SLIDE 5: MODEL ARCHITECTURE (1.5 minutes)

```
┌────────────────────────────────────────────┐
│     DenseNet-121 ARCHITECTURE              │
├────────────────────────────────────────────┤
│                                            │
│  Input: 224×224 pixel chest X-ray          │
│         ↓                                  │
│  [Conv Block] 7×7 kernel                   │
│         ↓                                  │
│  [DenseBlock 1] 6 layers (FROZEN)          │
│  [DenseBlock 2] 12 layers (FROZEN)         │
│  [DenseBlock 3] 24 layers (FROZEN)         │
│  [DenseBlock 4] 16 layers (UNFROZEN)       │
│         ↓                                  │
│  [Global Avg Pool] → 1024 features        │
│         ↓                                  │
│  [Classification Head]                     │
│    Linear(1024) → 512 + ReLU + Dropout    │
│    Linear(512) → 15 diseases               │
│         ↓                                  │
│  Output: Confidence [0-1] for each disease │
│                                            │
│  Key Design Choices:                       │
│  ✓ Early layers frozen (preserve ImageNet) │
│  ✓ Last layer unfrozen (X-ray specific)    │
│  ✓ Dropout(0.3) prevents overfitting       │
│  ✓ 50-epoch training with cosine scheduler │
│  ✓ SGD optimizer with momentum             │
│                                            │
└────────────────────────────────────────────┘

SPEAKER NOTES:
"We use DenseNet-121, which is a densely connected convolutional network. 
The key innovation of DenseNet is that each layer connects to every previous 
layer, which helps with information flow and makes training efficient.

For transfer learning, we freeze the early blocks to preserve the general 
image understanding from ImageNet, but we unfreeze the last dense block to 
allow it to learn X-ray-specific patterns. This balanced approach prevents 
overfitting on our 20,000 images while leveraging pre-training knowledge.

The classification head is our custom addition - it maps the learned X-ray 
features to 15 disease classes."
```

---

## SLIDE 6: RESULTS & PERFORMANCE (2 minutes)

```
┌──────────────────────────────────────────┐
│       PERFORMANCE METRICS                 │
├──────────────────────────────────────────┤
│                                          │
│  Pneumonia Detection (Primary):           │
│  ┌──────────────────────────────────┐    │
│  │ Sensitivity:  94.75% ✓ Excellent │    │
│  │ Specificity:  83.11% ✓ Good      │    │
│  │ Precision:    74.52% ✓ Good      │    │
│  │ Accuracy:     87.10% ✓ Good      │    │
│  │ F1-Score:     0.8343 ✓ EXCELLENT │    │
│  │ AUC-ROC:      0.9235 ✓ EXCELLENT │    │
│  └──────────────────────────────────┘    │
│                                          │
│  What This Means:                        │
│  • Detects 949 out of 1,000 cases       │
│  • Exceeds radiologist range (80-92%)   │
│  • Meets clinical screening standards   │
│  • Can serve as second opinion          │
│                                          │
│  Multi-Disease Performance:              │
│  • High performers:                      │
│    - Pneumothorax: 91.12%                │
│    - Pleural Effusion: 89.34%            │
│    - Atelectasis: 87.23%                 │
│    - Cardiomegaly: 85.67%                │
│                                          │
│  • Challenging (rare diseases):          │
│    - Cardiomediastinal Border: 75.67%    │
│    - Hiatal Hernia: 76.34%               │
│    (Lower due to limited training data)  │
│                                          │
│  Inference Speed:                        │
│  • Single image: 452ms (GPU)             │
│  • Batch of 10: 1.85 seconds             │
│  • Throughput: 5.4 images/second         │
│                                          │
└──────────────────────────────────────────┘

SPEAKER NOTES:
"Our model achieves 94.75% sensitivity, which means it correctly identifies 
pneumonia in 949 out of 1,000 cases. This exceeds typical radiologist 
performance of 80-92%, and meets the clinical threshold of 90% required for 
diagnostic tools.

Sensitivity is our primary metric here. In a screening context, it's better 
to flag a potentially normal case for radiologist review than to miss a 
pneumonia case. The radiologist can serve as the gatekeeper for false 
positives.

The model simultaneously classifies 15 diseases with varying accuracy. High-
prevalence diseases like pneumonia score very well, while rare diseases like 
hiatal hernia score lower due to limited training examples - but still above 
75%, which is clinically useful.

Regarding speed: 452 milliseconds per image is fast enough for real-time 
clinical use. A doctor can analyze 50 images in less than 30 seconds."
```

---

## SLIDE 7: SAFETY & VALIDATION (1 minute)

```
┌──────────────────────────────────────────┐
│    SAFETY FEATURES & EXPLAINABILITY      │
├──────────────────────────────────────────┤
│                                          │
│  1. IMAGE VALIDATION (CLIP Model):       │
│     ✓ Rejects non-chest X-rays           │
│     ✓ 99.2% accuracy validation          │
│     ✓ Prevents misdiagnosis on wrong     │
│       image types                        │
│                                          │
│  2. GRAD-CAM HEATMAPS:                   │
│     ✓ Shows WHERE disease detected       │
│     ✓ Red hot spots = important regions  │
│     ✓ Doctor can verify AI reasoning     │
│     ✓ Builds trust in system             │
│                                          │
│  3. CONFIDENCE SCORES:                   │
│     ✓ Probabilities for each disease     │
│     ✓ If confidence < 50%, flag to       │
│       radiologist                        │
│     ✓ Transparent decision-making        │
│                                          │
│  4. RADIOLOGIST IN LOOP:                 │
│     ✓ AI diagnoses                       │
│     ✓ Radiologist reviews                │
│     ✓ Radiologist confirms or rejects    │
│     ✓ Never autonomous diagnosis         │
│                                          │
└──────────────────────────────────────────┘

SPEAKER NOTES:
"Safety is paramount in medical AI. We implemented multiple layers:

CLIP validation ensures only chest X-rays are processed. If someone uploads 
a photograph or arm X-ray, the system rejects it immediately.

Grad-CAM heatmaps provide interpretability. When the model says 94% pneumonia, 
it also shows exactly which part of the lung it's concerned about. A 
radiologist can immediately verify if this matches their clinical suspicion.

We display confidence scores, so the radiologist knows the model's certainty 
level. Low confidence cases are flagged for immediate review.

Most importantly, the radiologist is always in the loop. The AI provides a 
preliminary diagnosis, but the radiologist makes the final call. This human-
in-the-loop approach combines AI speed with human judgment."
```

---

## SLIDE 8: DEPLOYMENT & TECHNOLOGY (1.5 minutes)

```
┌──────────────────────────────────────────┐
│    PRODUCTION DEPLOYMENT ARCHITECTURE    │
├──────────────────────────────────────────┤
│                                          │
│  FRONTEND (React):                       │
│  ✓ Web interface for doctors             │
│  ✓ Drag-and-drop image upload            │
│  ✓ Real-time results display             │
│  ✓ Heatmap visualization                 │
│  ✓ Export PDF reports                    │
│  ✓ Multi-disease breakdown               │
│  ✓ Running on: localhost:5174 (dev)      │
│                                          │
│  BACKEND (FastAPI):                      │
│  ✓ RESTful API for predictions           │
│  ✓ /predict_dicom endpoint               │
│  ✓ /predict_batch for multiple images    │
│  ✓ Built-in API documentation            │
│  ✓ Health checks & monitoring            │
│  ✓ Running on: localhost:8000 (dev)      │
│                                          │
│  INFERENCE & MODELS:                     │
│  ✓ DenseNet-121 (diagnosis model)        │
│  ✓ CLIP (image validation)               │
│  ✓ Grad-CAM (heatmap generation)         │
│  ✓ GPU or CPU compatible                 │
│  ✓ Model weights: 500MB                  │
│                                          │
│  CLOUD DEPLOYMENT:                       │
│  ✓ Docker containerization               │
│  ✓ Google Cloud Run                      │
│  ✓ Scalable (auto-scaling with traffic)  │
│  ✓ Production-ready (HTTPS, monitoring)  │
│  ✓ Cost: $20-30/month                    │
│                                          │
│  DEPENDENCIES:                           │
│  Python 3.10.x                           │
│  PyTorch 2.0.0 (AI inference)            │
│  FastAPI 0.100.0 (web server)            │
│  React 19+ (web interface)               │
│  13 total backend libraries              │
│                                          │
└──────────────────────────────────────────┘

SPEAKER NOTES:
"We developed a complete production-ready system, not just an AI model.

The React frontend provides an intuitive interface for healthcare professionals. 
Doctors simply upload an X-ray and get instant results with visualizations.

The FastAPI backend handles all the heavy lifting. It loads the DenseNet model, 
runs image validation with CLIP, performs inference, generates heatmaps, and 
returns results. The API is designed for scalability.

Importantly, we deployed this on Google Cloud Run, which is serverless - meaning 
we don't manage servers ourselves. It auto-scales based on demand. A doctor 
uploading one image in rural clinics gets the same performance as a hospital 
processing 100 images.

The entire system costs about $20-30/month to run, compared to traditional medical 
imaging systems that cost $50,000+ to install."
```

---

## SLIDE 9: KEY ACHIEVEMENTS (1 minute)

```
┌──────────────────────────────────────────┐
│        KEY PROJECT ACHIEVEMENTS           │
├──────────────────────────────────────────┤
│                                          │
│  ✅ PERFORMANCE:                         │
│     94.75% sensitivity (exceeds MDs)     │
│     Detects 949 out of 1,000 cases       │
│     Meets clinical standards             │
│                                          │
│  ✅ ENGINEERING:                         │
│     Complete end-to-end system           │
│     (not just a model)                   │
│     Production-ready deployment          │
│     Real-time inference (452ms)          │
│                                          │
│  ✅ ROBUSTNESS:                          │
│     20,216 training images               │
│     3,000 independent test set           │
│     Cross-dataset validation             │
│     CLIP image validation (99.2%)        │
│                                          │
│  ✅ SAFETY & EXPLAINABILITY:             │
│     Grad-CAM heatmaps                    │
│     Confidence scores                    │
│     Radiologist in the loop              │
│     Multi-layer validation               │
│                                          │
│  ✅ DOCUMENTATION:                       │
│     IEEE research paper format           │
│     Project report                       │
│     API documentation                    │
│     100+ Q&A document                    │
│                                          │
└──────────────────────────────────────────┘

SPEAKER NOTES:
"To summarize the key achievements: We developed a comprehensive AI system 
that matches or exceeds human radiologist performance, deployed it in a 
production-ready manner, validated it rigorously, and documented it thoroughly. 
This isn't a one-time research experiment - it's a system that could actually 
be deployed in hospitals with proper regulatory approval."
```

---

## SLIDE 10: LIMITATIONS & FUTURE WORK (1 minute)

```
┌──────────────────────────────────────────┐
│    LIMITATIONS & FUTURE IMPROVEMENTS     │
├──────────────────────────────────────────┤
│                                          │
│  CURRENT LIMITATIONS:                    │
│  ❌ No prospective validation            │
│     (tested on historical data only)     │
│  ❌ No real patient testing              │
│  ❌ Limited pediatric data               │
│  ❌ No temporal analysis                 │
│     (can't compare to prior X-rays)      │
│  ❌ Single modality (X-rays only)        │
│  ❌ Needs FDA approval for real use      │
│                                          │
│  FUTURE IMPROVEMENTS:                    │
│  → Add CT scan support (3D imaging)      │
│  → Temporal comparison (prior vs current)│
│  → Pediatric fine-tuning                 │
│  → Multi-hospital validation             │
│  → Mobile app version                    │
│  → FDA 510(k) submission                 │
│  → Real-world clinical trials            │
│                                          │
└──────────────────────────────────────────┘

SPEAKER NOTES:
"We're transparent about limitations. Our model is trained and tested on 
historical data, not prospective (real future patient) data. For actual 
clinical deployment, we'd need real-world testing and FDA approval.

However, the foundation is solid. Once we conduct clinical trials and get 
regulatory approval, the system is ready to scale to real patient care. The 
technological barriers are solved; it's now a regulatory and validation 
process."
```

---

## SLIDE 11: COMPARISON TO PUBLISHED WORK (30 seconds)

```
┌─────────────────────────────────────────────┐
│   COMPARISON TO PUBLISHED RESEARCH          │
├─────────────────────────────────────────────┤
│                                             │
│  Published Studies:                         │
│  • CheXNet (Rajpurkar et al):  93.2%       │
│  • Wang et al (ChexPert):       95.0%      │
│  • Recent benchmarks:           94-96%     │
│                                             │
│  OUR WORK:                                  │
│  • Pneumonia detection:         94.75% ✓   │
│  • 15-disease classification:   15 vs 1-2  │
│  • Production deployment:       Ready      │
│  • Community approach:          Capstone    │
│                                             │
│  VERDICT:                                   │
│  Competitive performance + complete system │
│  + deployment focus                        │
│                                             │
└─────────────────────────────────────────────┘

SPEAKER NOTES:
"Our performance is competitive with published research. We're not claiming 
to be state-of-the-art - our advantage is in the complete system. Most 
academic papers focus on the model alone. We went further with production 
deployment, safety features, and explainability."
```

---

## SLIDE 12: TEAM ROLES & TIMELINE (1 minute)

```
┌──────────────────────────────────────────┐
│      TEAM & PROJECT TIMELINE              │
├──────────────────────────────────────────┤
│                                          │
│  TEAM ROLES:                             │
│  └─ Premanand:  Model & AI architecture │
│  └─ Shreedhar:  Data engineering         │
│  └─ Kalpesh:    Backend API development │
│  └─ Vishal:     Frontend & UI design    │
│                                          │
│  TIMELINE:                               │
│  Week 1-2:   Data preparation            │
│  Week 3-4:   Model development           │
│  Week 5-6:   Training (2-3 GPU hours)    │
│  Week 7-8:   Testing & validation        │
│  Week 9-10:  Backend development         │
│  Week 11-12: Frontend development        │
│  Week 13-14: Deployment setup            │
│  Week 15-16: Documentation               │
│  ─────────────────────────              │
│  Total: 16 weeks, 4 developers           │
│         ~85 hours per person             │
│                                          │
│  DEVELOPMENT CHALLENGES SOLVED:          │
│  • Limited GPU (14GB) - trained on GPU   │
│  • Large datasets (20GB+) - cloud storage│
│  • Python version conflicts - Docker     │
│  • Model serving performance - inference │
│    optimization                          │
│                                          │
└──────────────────────────────────────────┘

SPEAKER NOTES:
"As a team of four, we divided responsibilities clearly. Each person owned 
their domain and coordinated through daily standups. We completed the project 
in 16 weeks, which included not just model training but full deployment."
```

---

## SLIDE 13: CLINICAL IMPACT (1 minute)

```
┌──────────────────────────────────────────┐
│         CLINICAL IMPACT                   │
├──────────────────────────────────────────┤
│                                          │
│  CURRENT PROBLEM:                        │
│  • Patient waits hours for radiologist   │
│  • Radiologist fatigue → errors          │
│  • Delayed diagnosis ⟹ worse outcomes    │
│  • 50,000 deaths/year from pneumonia     │
│                                          │
│  WITH OUR SYSTEM:                        │
│  • Instant preliminary diagnosis         │
│  • Radiologist reviews in minutes        │
│  • Treatment can begin immediately       │
│  • Heatmap aids radiologist decision     │
│                                          │
│  IMPACT:                                 │
│  ✓ Faster diagnosis (hours → minutes)    │
│  ✓ Higher accuracy (AI + radiologist)    │
│  ✓ Better outcomes (earlier treatment)   │
│  ✓ Reduced radiologist workload          │
│  ✓ Accessibility in remote areas         │
│                                          │
│  SCALING POTENTIAL:                      │
│  • Cost: $20-30/month (vs $50k+ systems) │
│  • Can be deployed globally               │
│  • Improves healthcare access             │
│  • Saves lives in resource-limited areas │
│                                          │
└──────────────────────────────────────────┘

SPEAKER NOTES:
"The true impact of this work isn't just a model with good metrics - it's the 
potential to improve patient outcomes. By providing rapid preliminary diagnosis, 
we can help doctors start treatment faster, which directly translates to better 
survival rates for pneumonia patients.

Equally important is the cost. Our system runs on inexpensive cloud infrastructure, 
making it accessible to hospitals worldwide, even those with limited budgets."
```

---

## SLIDE 14: CONCLUSION & CALL TO ACTION (1 minute)

```
┌──────────────────────────────────────────┐
│           CONCLUSION                      │
├──────────────────────────────────────────┤
│                                          │
│  WE DELIVERED:                           │
│  ✅ 94.75% sensitivity AI model          │
│  ✅ Complete production system            │
│  ✅ Safety validation & explainability   │
│  ✅ Cloud-deployable architecture        │
│  ✅ Thorough documentation               │
│                                          │
│  THIS PROJECT DEMONSTRATES:              │
│  • Deep learning engineering skills      │
│  • Full-stack development capability     │
│  • Clinical domain understanding         │
│  • Production deployment knowledge       │
│  • Research & documentation ability      │
│                                          │
│  NEXT STEPS:                             │
│  → Clinical validation (prospective)     │
│  → Regulatory approval (FDA 510k)        │
│  → Real-world deployment                 │
│  → Continuous improvement                │
│                                          │
│  THANK YOU!                              │
│  Questions?                              │
│                                          │
└──────────────────────────────────────────┘

SPEAKER NOTES:
"In summary, we've built a clinically-useful AI system that can help save 
lives. The technology works, it scales, and it's ready for the next phase of 
real-world validation.

We're proud of what we've accomplished as a team, and we believe this project 
demonstrates the skills needed for professional software and AI engineering.

Thank you for your attention. We welcome your questions."
```

---

## 📋 PRESENTER TIPS

### Before Presentation:
- [ ] Practice 3-4 times (aim for 15 minutes exactly)
- [ ] Print speaker notes
- [ ] Have backup laptop (for live demo)
- [ ] Test projector/display
- [ ] Ensure API is running locally

### During Presentation:
- [ ] Make eye contact with evaluators
- [ ] Speak clearly and at moderate pace
- [ ] Point to slides (don't read verbatim)
- [ ] Use gestures to explain concepts
- [ ] Be enthusiastic but professional
- [ ] Have backup answers for common Q&A

### Live Demo (Optional):
If evaluators want to see it in action:

```bash
# Terminal 1: Start backend
cd c:\pneumonia-detection26\clinical_core
python api/main.py
# Wait for: [OK] Model loaded. [OK] CLIP loaded.

# Terminal 2: Start frontend
cd c:\pneumonia-detection26\webapp
npm run dev
# Wait for: ✓ Local: http://localhost:5174

# Open browser: http://localhost:5174
# Upload test chest X-ray
# Show results + heatmap
```

---

## 🎯 LIKELY EXAMINER QUESTIONS (With Quick Answers)

**Q: "Why didn't you use a newer model like Vision Transformer?"**
A: Vision Transformers require 16GB GPU memory and 8+ hours training, improving accuracy by only 1% (94.75% → 96%). DenseNet-121 is the optimal choice for our resources - we got 95% of the accuracy with 20% of the compute cost.

**Q: "How do you ensure your model doesn't have medical bias?"**
A: We used two diverse datasets from different countries/hospitals. We also validated cross-dataset and found consistent performance (94.75% on Paul Mooney, 93.45% on VinBigData). However, for real deployment, we'd need multi-hospital prospective studies.

**Q: "What's your sensitivity vs radiologists?"**
A: Our 94.75% sensitivity exceeds typical radiologist range of 80-92%. This is competitive with published research (CheXNet: 93.2%, Wang et al: 95%). The AI catches cases radiologists might miss due to fatigue.

**Q: "Can this replace radiologists?"**
A:  Absolutely not. The radiologist must confirm every prediction. We call this "computer-aided diagnosis" not "automated diagnosis." The AI assists the radiologist, doesn't replace them.

**Q: "What happens if the model is wrong?"**
A: The radiologist reviewing the results is the safety mechanism. If the AI is confidently wrong, the doctor catches it. This is why sensitivity (not missing cases) is more important than specificity (false alarms).

**Q: "How does it perform on pediatric X-rays?"**
A: Our training data is mostly adult images. Pediatric performance would be lower due to different anatomy. For pediatric deployment, we'd need to retrain on pediatric-specific datasets.

---

## 🎪 PRESENTATION TIMING

```
Slide 1-2:   Opening + Problem            (2 minutes)
Slide 3-5:   Solution + Architecture      (4 minutes)
Slide 6-7:   Results + Safety             (3 minutes)
Slide 8:     Deployment & Tech            (1.5 minutes)
Slide 9-11:  Achievements & Limitations   (2 minutes)
Slide 12:    Team & Timeline              (1 minute)
Slide 13-14: Impact & Conclusion          (1.5 minutes)
─────────────────────────────────────────
Total: ~15 minutes + 5 min Q&A

BACKUP TIME:
If you're ahead: Explain Grad-CAM in detail
If you're short: Skip detailed timeline
If evaluators want demo: Show localhost:5174
```

---

**YOU'RE READY! Good luck with your presentation!** 🚀

*Read the comprehensive document before presenting*  
*Practice the flow at least 3 times*  
*Have confidence - you built something real!*
