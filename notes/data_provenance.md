# Data provenance

## D1 – Kaggle "PCOS Detection using Ultrasound Images"

- Author: Anagha Choudhari
- Link: https://www.kaggle.com/datasets/anaghachoudhari/pcos-detection-using-ultrasound-images
- Downloaded on: 2026-12-17
- Licence: ________
- Version (if shown on Kaggle): ________
- File downloaded: archive.zip
- Image counts:
  - train/infected: _781___
  - train/notinfected: _1143___
  - test/infected: _787___
  - test/notinfected: ___1145_
  - Total: _3856___
- Notes: ________

## D2 – PCOSGen (train + test)

- Authors: Handa P, Saini A, Dutta S, Pathak H, Choudhary N, Goel N, Dhanao JK
- Links: https://zenodo.org/records/14592001 (train), https://zenodo.org/records/14591782 (test)
- DOIs: 10.5281/zenodo.14592001 (train), 10.5281/zenodo.14591782 (test)
- Downloaded on: 2026-12-17
- Licence: CC BY 4.0
- Files downloaded: "updated train dataset.zip" (72.3 MB), "updated test dataset.zip" (20.6 MB)
- Sources of images (per PelviNeXt paper): YouTube, ultrasoundcases.info, Kaggle; annotated by a gynaecologist in New Delhi

### Image counts
- Train: 3,200 images (folder: "updated train dataset/images")
- Test: 1,468 images (folder: "updated test dataset/images")
- Total: 4,668 (matches PelviNeXt paper)

### Label files
- Train: class_label.xlsx – ____ data rows
- Test: class label.csv – ____ data rows
- Columns:
  1. imagePath – image file name
  2. "Class label (whether the ultrasound images appears normal or has some abnormality)" – values: "Appears normal" / "Appears abnormal"
  3. "Class label (whether polycystic ovary is visible or not visible)" – values: "Visible" / "Not-visible"

### Label counts
| | Train | Test | Total |
|---|---|---|---|
| Appears normal | ____ | ____ | ____ |
| Appears abnormal | ____ | ____ | ____ |
| PCO visible | ____ | ____ | ____ |
| PCO not visible | ____ | ____ | ____ |
| Abnormal + visible | ____ | ____ | ____ |
| Abnormal + not visible | ____ | ____ | ____ |
| Normal + visible (conflict, expect 0) | ____ | ____ | ____ |
| Normal + not visible | ____ | ____ | ____ |

PelviNeXt reported 1,319 normal / 3,349 abnormal in total – compare with ours: ____

### Decisions
- Primary label: column 2 (normal vs abnormal) – official challenge label, comparable with PelviNeXt.
- Secondary label: column 3 (polycystic ovary visible vs not) – PCOS-specific; used as an additional analysis.
- Note: "abnormal" is not the same as PCOS (e.g. 100image71.jpg is abnormal but PCO not visible).

### Observations
- Two file-name patterns: "image3814.jpg" and "185image11.jpg" – the second may indicate image source; to investigate.
- Label verification by eye: checked ____ images per class on ____ (date) – labels looked correct: yes / no