# CMAF-IDC Failure Case Analysis

This repository contains a reproducible, modular implementation for IDC histopathology classification and reviewer-requested qualitative error analysis.

The workflow supports:

1. patient-level scanning and splitting of the IDC dataset;
2. CMAF-Net-style IDC training using a ResNet-18 spatial branch and MobileViT contextual branch;
3. test-set evaluation with validation-selected thresholding;
4. extraction of representative false-positive and false-negative samples;
5. image-derived morphology-proxy analysis;
6. Grad-CAM visualization;
7. publication-quality failure-case figures with Ground Truth, Model Prediction, and Grad-CAM in one row.

## Dataset structure

Expected IDC folder structure:

```text
IDC/
  8863/
    0/
      *_class0.png
    1/
      *_class1.png
  8864/
    0/
    1/
  ...
```

Class convention:

- `0` = benign / non-IDC
- `1` = malignant / IDC

## Installation

Create an environment:

```powershell
conda create -n cmaf_idc python=3.10 -y
conda activate cmaf_idc
```

Install PyTorch with CUDA 11.8:

```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

Install the remaining packages:

```powershell
pip install -r requirements.txt
```

Optional Jupyter kernel:

```powershell
python -m ipykernel install --user --name cmaf_idc --display-name "Python (cmaf_idc)"
```

## 1. Prepare patient-level splits

```powershell
python scripts/prepare_splits.py ^
  --data-root "your path\Datasets\IDC" ^
  --output-dir "your path\Datasets\IDC_patient_level_splits"
```

This creates:

```text
train.csv
val.csv
test.csv
dataset_summary.csv
```

## 2. Train the CMAF-Net-style IDC model

```powershell
python scripts/train_idc.py ^
  --train-csv "your path\Datasets\IDC_patient_level_splits\train.csv" ^
  --val-csv "your path\Datasets\IDC_patient_level_splits\val.csv" ^
  --output-dir "your path\Datasets\IDC_outputs" ^
  --epochs 10 ^
  --batch-size 32
```

The best checkpoint is saved as:

```text
best_cmafnet_idc_reproduced.pth
```

## 3. Evaluate on the test set

```powershell
python scripts/evaluate_idc.py ^
  --test-csv "your path\Datasets\IDC_patient_level_splits\test.csv" ^
  --val-csv "your path\Datasets\IDC_patient_level_splits\val.csv" ^
  --checkpoint "your path\Datasets\IDC_outputs\best_cmafnet_idc_reproduced.pth" ^
  --output-dir "your path\Datasets\IDC_outputs"
```

This creates:

```text
test_predictions_with_errors.csv
test_metrics.json
validation_thresholds.csv
test_confusion_matrix_idc.png
```

## 4. Generate failure-case figures and morphology summaries

```powershell
python scripts/make_failure_figures.py ^
  --predictions-csv "your path\Datasets\IDC_outputs\test_predictions_with_errors.csv" ^
  --checkpoint "your path\Datasets\IDC_outputs\best_cmafnet_idc_reproduced.pth" ^
  --output-dir "your path\Datasets\IDC_outputs\failure_analysis" ^
  --n-fp 4 ^
  --n-fn 4 ^
  --rows-per-page 4
```

This creates:

```text
morphology_summary_correct_vs_misclassified.csv
morphology_summary_false_negative_vs_correct_malignant.csv
failure_cases_triplet_publication_idc_page1.png
failure_cases_triplet_publication_idc_page1.pdf
failure_cases_triplet_publication_idc_page2.png
failure_cases_triplet_publication_idc_page2.pdf
```

