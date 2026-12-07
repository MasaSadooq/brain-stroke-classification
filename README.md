# Brain Stroke Classification Using Deep Learning

An academic computer vision project comparing four CNN architectures for classifying brain CT images into Normal, Ischemia and Bleeding categories. Developed by Masa Saddouq, 2025–2026.

## Dataset and methodology
- [Brain Stroke CT Dataset (Kaggle)](https://www.kaggle.com/datasets/ozguraslank/brain-stroke-ct-dataset): 6,650 images (4,427 normal, 1,130 ischemia, 1,093 bleeding).
- 70/15/15 train, validation and test split; 224 × 224 resizing, ImageNet normalization and training augmentation.
- Custom CNN trained from scratch; ResNet18, EfficientNetB0 and VGG16 using transfer learning.
- Adam, cross-entropy loss, three candidate configurations per architecture, three-fold cross-validation and ten-epoch final training.
- Evaluation includes confusion matrices, learning curves, model size and a separate 200-image binary stroke-detection evaluation.

## Reported internal test results

| Model | Accuracy | Weighted precision | Weighted recall | Weighted F1 |
|---|---:|---:|---:|---:|
| Custom CNN | 83.58% | 83.52% | 83.58% | 82.16% |
| ResNet18 | 79.98% | 78.71% | 79.98% | 78.97% |
| EfficientNetB0 | 79.98% | 79.31% | 79.98% | 78.68% |
| VGG16 | 76.78% | 74.67% | 76.78% | 74.74% |

Custom CNN achieved the highest internal accuracy. EfficientNetB0 had the smallest reported model footprint (15.59 MB). On the external binary evaluation, Custom CNN achieved 82.5% accuracy and 61.43% stroke recall. Internal weighted recall is not stroke-specific sensitivity and is not directly comparable with external binary recall.

## Interactive prototype
The Gradio interface accepts a CT image, allows selection of one of four models, and returns a predicted class and model confidence score. It is a demonstration, not a clinically validated diagnostic system.

## Repository contents
- `brain_stroke_classification.ipynb` — training, evaluation and Gradio prototype.
- `Brain_Stroke_Classification_Report.pdf` — portfolio technical report.
- `requirements.txt` — main Python dependencies (unpinned).

## Running the project
1. Open the notebook in Google Colab, preferably with a GPU runtime.
2. Download the dataset and place it in Google Drive. Update `original_path`, `clean_path` and `save_path` to match your own folders. Use a dedicated output folder: the preparation cell deletes the existing `clean_path` before rebuilding it.
3. Install missing dependencies from `requirements.txt` and run the training and evaluation cells in order. The external evaluation requires `External_Test/PNG` and `External_Test/labels.csv`.
4. Update the Gradio cell's model path to the saved weights and launch the interface. Dataset files and trained weights are not included.

## Limitations and future work
Class imbalance, unverified patient-level separation, limited external recall and lack of explainability restrict clinical applicability. The tuning table records dropout candidates, but the model builder does not apply those candidate values. Future work includes patient-level validation, class balancing, Grad-CAM, confidence calibration and larger multi-site datasets.

**For research and educational demonstration only. Not for clinical diagnosis.**
