# Dataset Usage and Label Mapping

## Purpose

This document explains exactly how the two datasets in this project are used and which diseases they support.

## Dataset 1: Paul Mooney Pneumonia Dataset

Location:

```text
clinical_core/data/dataset_pneumonia/
```

Expected structure:

```text
clinical_core/data/dataset_pneumonia/
  train/
    NORMAL/
    PNEUMONIA/
  test/
    NORMAL/
    PNEUMONIA/
```

### What it contains

Paul Mooney is a binary chest X-ray dataset. Its labels are:

```text
NORMAL
PNEUMONIA
```

### How it is used

The project loader converts every Paul Mooney image into a 15-position label vector:

- NORMAL: all disease positions are zero
- PNEUMONIA: position 0 is set to one

Therefore, Paul Mooney directly supports:

| Output | Supported |
|---|---|
| Pneumonia | Yes |
| Normal / no pneumonia | Yes |
| Aortic enlargement | No |
| Atelectasis | No |
| Cardiomegaly | No |
| Other diseases | No |

Paul Mooney should be described as the pneumonia-focused dataset, not as a 15-disease dataset.

## Dataset 2: VinBigData Dataset

Location:

```text
clinical_core/data/vinbigdata/
```

Expected structure:

```text
clinical_core/data/vinbigdata/
  train.csv
  train/
  test.csv
  test/
```

The annotation CSV connects image IDs with disease labels and bounding-box information.

### Actual classes in the project CSV

The current `train.csv` contains these class IDs:

| Class ID | Actual VinBigData class |
|---:|---|
| 0 | Aortic enlargement |
| 1 | Atelectasis |
| 2 | Calcification |
| 3 | Cardiomegaly |
| 4 | Consolidation |
| 5 | ILD |
| 6 | Infiltration |
| 7 | Lung Opacity |
| 8 | Nodule/Mass |
| 9 | Other lesion |
| 10 | Pleural effusion |
| 11 | Pleural thickening |
| 12 | Pneumothorax |
| 13 | Pulmonary fibrosis |
| 14 | No finding |

### What it supports

VinBigData provides the multi-label radiological findings listed above. One image can have more than one positive disease label.

For example, one X-ray may contain both Cardiomegaly and Pleural effusion. The loader creates a multi-label vector by setting each corresponding class position to one.

VinBigData does not contain a class literally named `Pneumonia`. Findings such as Consolidation, Infiltration, or Lung Opacity may be related to pneumonia-like abnormalities, but they should not automatically be renamed Pneumonia without a medically validated mapping.

## Combined Training Design

The intended combined training flow is:

```text
VinBigData
  Multi-label radiological findings
          +
Paul Mooney
  Pneumonia versus normal images
          ↓
Combined 15-output model
          ↓
combined_best_model.pth
```

Approximate dataset sizes used in project documentation:

| Dataset | Approximate images | Main purpose |
|---|---:|---|
| VinBigData | 15,000 | Multi-label radiological findings |
| Paul Mooney | 5,216 | Pneumonia-focused binary learning |
| Combined training total | 20,216 | Combined model training |

The combined loader creates a training dataset containing both sources. It uses 15-position label vectors so that both datasets can be passed through the same neural-network output layer.

## Important Label-Mapping Warning

The repository contains inconsistent label definitions between the current API and some training scripts.

The API currently displays this type of order:

```text
0  Pneumonia/Infiltrate
1  Aortic enlargement
2  Cardiomegaly
3  Cardiomediastinal Border
4  SubQ emphysema
5  Fracture
6  Tuberculosis
7  Hiatal Hernia
8  ILD
9  Pneumothorax
10 Pleural Effusion
11 Atelectasis
12 No Finding
13 Other lesion
14 Mediastinal Shift
```

The actual VinBigData CSV uses a different order:

```text
0  Aortic enlargement
1  Atelectasis
2  Calcification
3  Cardiomegaly
4  Consolidation
5  ILD
6  Infiltration
7  Lung Opacity
8  Nodule/Mass
9  Other lesion
10 Pleural effusion
11 Pleural thickening
12 Pneumothorax
13 Pulmonary fibrosis
14 No finding
```

Some older project scripts also refer to pneumonia as index 4, while the combined loader maps Paul Mooney pneumonia to index 0.

### Consequence

The saved model outputs are only meaningful when the API label names exactly match the label order used during the model's training. Until this is checked and corrected, the project should not claim that all 15 API disease names are correctly mapped.

## Correct Academic Description

Use this wording in the report or presentation:

> The project combines the Paul Mooney pneumonia dataset with the VinBigData multi-label chest X-ray dataset. Paul Mooney contributes pneumonia-versus-normal examples, while VinBigData contributes multiple radiological findings. Both sources are converted into 15-position label vectors for combined model training. The label mapping must remain identical between training, evaluation, and API inference.

## What Is Needed for Live Prediction?

The deployed prediction service does not need the raw training datasets. It needs:

```text
clinical_core/models/combined_best_model.pth
clinical_core/models/densenet_vindr.py
clinical_core/models/grad_cam.py
clinical_core/api/main.py
```

The dataset is needed when you want to:

- retrain the model
- fine-tune the model
- evaluate performance
- reproduce the research results
- correct or verify label mappings
- add new labelled medical images

## What Should Be Published?

Publish:

- dataset names
- official dataset source links
- dataset sizes
- preprocessing method
- disease-label mapping
- train/test methodology
- model version and evaluation results

Do not publish or upload the complete raw datasets unless their licenses explicitly allow redistribution and the files are legally safe to share.

## Final Summary

```text
Paul Mooney  = Pneumonia vs Normal
VinBigData   = Multi-label radiological findings
Combined     = Shared 15-output training format
Live service = Uses model weights, not raw datasets
```

Before making strong international or clinical claims, verify that the deployed model's output order matches the actual labels used during training.
