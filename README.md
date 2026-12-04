# PneumoVision AI

AI-based pneumonia detection from chest X-ray images using EfficientNetB0 transfer learning. This is a college-level educational research prototype with a Streamlit interface, reproducible training flow, independent test evaluation, and Grad-CAM visualization.

## Features

- Public NORMAL/PNEUMONIA dataset acquisition from `hf-vision/chest-xray-pneumonia`.
- 224 x 224 RGB preprocessing, modest augmentation, stratified validation split, and class weighting.
- Frozen-backbone training followed by controlled upper-backbone fine-tuning.
- Accuracy, precision, sensitivity, specificity, F1-score, ROC-AUC, confusion matrix, ROC curve, and history plots.
- Upload-based inference with Grad-CAM explanation.

## Structure

```text
Pneumonia_AI/
|-- app.py
|-- train.py
|-- evaluate.py
|-- requirements.txt
|-- README.md
|-- data/
|-- models/
`-- outputs/
```

## Setup

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Run the workflow:

```powershell
python train.py
python evaluate.py
streamlit run app.py
```

`train.py` downloads the public dataset when `data/` has no recognizable class folders. It records verified image counts, class distribution, corrupt files, duplicate hashes, and image dimensions in `outputs/dataset_info.json`. The original TEST split is used only by `evaluate.py`; validation is stratified from the remaining training images.

## Verified run

The current workspace run used 5,856 images: 1,583 NORMAL and 4,273 PNEUMONIA. There were 0 corrupt files and 32 duplicate file hashes. The original test split contained 624 images and was evaluated at the locked threshold of 0.5.

Measured test metrics: accuracy `0.8237`, precision `0.7857`, sensitivity/recall `0.9872`, specificity `0.5513`, F1-score `0.8750`, and ROC-AUC `0.9608`. These values are generated in `outputs/metrics.json` and are not performance guarantees for clinical use.

## Generated files

The trained model is saved as `models/pneumonia_model.keras`. Evaluation writes `outputs/metrics.json`, `classification_report.txt`, `confusion_matrix.png`, `roc_curve.png`, and `training_history.png` when the corresponding data is available. The Streamlit app reads these actual files rather than hard-coded metrics.

## Limitations

This project does not establish clinical effectiveness. Grad-CAM is an explanatory aid and does not prove the presence or exact location of disease. Dataset shift, label quality, representation, calibration, and external validation remain important limitations.

## Medical disclaimer

This is an educational AI research prototype and is not a medical diagnostic device. Predictions should not be used for clinical decision-making or as a substitute for professional medical advice.

## Dataset attribution

Chest X-Ray Images (Pneumonia), derived from the Kermany et al. work and accessed through the public Hugging Face dataset repository `hf-vision/chest-xray-pneumonia`. Add the dataset's final verified counts to a project presentation only after `train.py` records them in `outputs/dataset_info.json`.
