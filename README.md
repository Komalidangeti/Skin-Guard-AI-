# SkinGuard AI: Deep Learning-Based Skin Lesion Classification for Early Melanoma Risk Screening

> **B.Tech CSE Final-Year Project Prototype**  
> **Current Progress: Approximately 50% (Milestone: Complete Working Implementation Through Lesion Segmentation)**

---

## 1. Project Objective
SkinGuard AI is a medical computer vision framework designed for **early melanoma risk screening and clinical decision support**. The objective of this project is to assist dermatological screening by combining:
1. **Automated Image Quality Screening**: Variance of Laplacian blur metrics, luma distribution, and exposure verification.
2. **Medical Image Preprocessing**: Standardized resizing (256×256), Gaussian noise reduction, LAB-space CLAHE contrast enhancement, and DullRazor hair artifact removal.
3. **Lesion Boundary Segmentation**: Lightweight U-Net architecture with skip connections (7.77M parameters) to isolate lesion margins from normal epidermis.
4. **Interactive Healthcare SaaS Frontend**: Streamlit-based web dashboard designed with a sage-green, ivory, and forest-green aesthetic for real-time inference and metric inspection.
5. **Deep Classification & Explainability (Upcoming Phase 2)**: EfficientNet-B0/B4 across 7 diagnostic categories, Grad-CAM attention heatmaps, and preliminary risk categorization.

*Medical Disclaimer: SkinGuard AI is an academic research prototype intended for decision support and risk screening. It does not provide definitive clinical diagnoses.*

---

## 2. Dataset Overview: HAM10000 & ISIC Benchmark
The project utilizes the **HAM10000 ("Human Against Machine with 10000 training images")** skin lesion dataset augmented with verified ground-truth segmentation masks from the **ISIC 2018 Task 1 Lesion Segmentation Challenge** (CC-0 Public Domain).

- **Total Images**: 10,015 unique high-resolution RGB images across `HAM10000_images_part_1` and `HAM10000_images_part_2`.
- **Metadata**: `HAM10000_metadata.csv` containing `lesion_id`, `image_id`, `dx`, `dx_type`, `age`, `sex`, and `localization`.
- **Unique Lesions**: 7,470 unique lesions across 10,015 images (2,545 records represent multiple images of the same lesion).
- **Diagnosis Categories (7 Classes)**:
  - `nv` - Melanocytic Nevi (*6,705 images / 66.95%*)
  - `mel` - Melanoma (*1,113 images / 11.11%*)
  - `bkl` - Benign Keratosis-like Lesions (*1,099 images / 10.97%*)
  - `bcc` - Basal Cell Carcinoma (*514 images / 5.13%*)
  - `akiec` - Actinic Keratoses / Bowen's Disease (*327 images / 3.27%*)
  - `vasc` - Vascular Lesions (*142 images / 1.42%*)
  - `df` - Dermatofibroma (*115 images / 1.15%*)
- **Segmentation Dataset Pairing**: Core HAM10000 classification images paired with official ISIC 2018 Task 1 binary masks (stored under `data/masks/` and `data/segmentation/`) for genuine U-Net training and empirical evaluation.

---

## 3. Project Structure
```text
SkinGuard-AI/
│
├── app.py                     # Main Streamlit application entry point & router
│
├── pages/                     # Frontend modules (Clean, connected workflow)
│   ├── dashboard.py           # Module 0: Overview, KPI cards, Plotly distribution chart
│   ├── image_upload.py        # Module 1: Drag-and-drop file uploader & benchmark sample selector
│   ├── quality_analysis.py    # Module 2: Variance of Laplacian blur, brightness & contrast checks
│   ├── preprocessing.py       # Module 3: 6-stage gallery (Resizing, Noise filter, CLAHE, DullRazor)
│   ├── segmentation.py        # Module 4: 4-panel U-Net inference, Dice/IoU metrics, mask download
│   ├── model_status.py        # Module 5: Engineering status matrix & U-Net architecture deep dive
│   └── analysis_history.py    # Module 6: Local audit log (JSON persistence & CSV export)
│
├── src/
│   ├── data/
│   │   ├── inspect_dataset.py # Phase 1: Comprehensive dataset summary & class plot
│   │   └── prepare_dataset.py # Phase 2: Integrity check & grouped stratified splitting
│   │
│   ├── preprocessing/
│   │   ├── image_quality.py   # Phase 3: Blur, brightness, contrast & quality threshold evaluation
│   │   └── preprocess_images.py # Phase 4: CLAHE, noise reduction & DullRazor hair removal
│   │
│   ├── models/
│   │   └── unet.py            # Phase 5: Modular U-Net model & Dice/BCE loss functions
│   │
│   ├── evaluation/
│   │   ├── visualize_segmentation.py # Phase 7: 4-panel segmentation visualization generator
│   │   └── evaluate_unet.py          # Phase 8: Empirical Dice, IoU & Pixel Accuracy evaluation
│   │
│   ├── ui/                    # UI Design System & Session State Engine
│   │   ├── styles.py          # Custom CSS matching the sage/ivory healthcare design palette
│   │   └── session_manager.py # Persistent multi-module state & audit log persistence
│   │
│   └── train_unet.py          # Phase 6: U-Net training pipeline with ModelCheckpoint
│
├── models/
│   └── unet_best.keras        # Saved trained U-Net model checkpoint (93.5 MB)
│
├── data/
│   ├── raw/                   # Original dataset archives
│   ├── processed/             # Cached artifacts
│   ├── masks/                 # Ground-truth binary segmentation masks (ISIC 2018 Benchmark)
│   ├── segmentation/          # Paired images and masks for training/testing
│   └── splits/                # Leak-free train, validation, and test CSV manifests
│
├── outputs/                   # Generated reports, CSV logs, and visual figures
│   ├── analysis_history.json  # Local audit log of past analyses
│   ├── dataset_summary.txt    # Metadata verification report
│   ├── class_distribution.png # Seven-class diagnostic bar chart
│   ├── image_quality_results.csv # Empirical batch quality audit
│   ├── unet_training_history.png # U-Net training and loss curves
│   ├── unet_evaluation.txt    # Test set empirical segmentation evaluation
│   ├── quality_examples/      # Sample good/poor quality figures
│   ├── preprocessing_examples/# 4-panel before/after preprocessing comparisons
│   └── segmentation_results/  # 4-panel segmentation evaluation figures
│
├── assets/
│   └── logo.png               # Clinical branding badge
│
├── requirements.txt           # Project dependencies (TensorFlow, OpenCV, Streamlit, Plotly, etc.)
└── README.md
```

---

## 4. UI/UX Design System: Healthcare SaaS Reference
The interface reproduces the visual language of the reference medical dashboard:
- **Main Background**: Soft Sage-Green (`#C7D2BD`)
- **Sidebar**: Muted Green (`#709276`)
- **Primary Action Buttons**: Forest Green (`#456F4F`)
- **Content Panels**: Crisp White (`#FFFFFF`) and Warm Ivory (`#F4F6EF`)
- **Accent Badges**: Soft Yellow (`#F2E8B5`) and Light Sage (`#E8EEE3`)
- **Primary Text**: Dark Charcoal Slate (`#30362F`)
- **Secondary Text**: Muted Olive Gray (`#737C70`)
- **Typography**: Headings set in *Playfair Display*; UI controls, metric values, and body set in *Poppins*.

---

## 5. Completed Implementation (50% Milestone Summary)

### Phase 1: Dataset Inspection & Integrity Audit
- Automated verification of 10,015 images on disk and matching metadata entries.
- Missing values detection (`age`: 57 missing) and duplicate ID tracking.
- Output: `outputs/dataset_summary.txt` and `outputs/class_distribution.png`.

### Phase 2: Leak-Free Group-Stratified Splitting
- Stratified splitting grouped by `lesion_id` to strictly prevent patient data leakage across splits.
- Split distribution: **70% Train** (7,002 images), **15% Validation** (1,519 images), **15% Test** (1,494 images).
- Confirmed **0 lesion overlap** across train, validation, and test partitions.
- Output: `data/splits/train.csv`, `validation.csv`, `test.csv`.

### Phase 3: Image Quality Checking Module
- Evaluates spatial matrix resolution, Variance of Laplacian blur score, and brightness.
- Evaluates focus against project threshold (`blur_threshold = 30.0`, `min_brightness = 20.0`, `max_brightness = 240.0`).
- Provides real-time visual gauge indicators and clinical acceptability verdicts (GOOD vs POOR).

### Phase 4: Medical Image Preprocessing Pipeline
- Standardized RGB loading, resizing (256×256), and float32 pixel normalization [0.0, 1.0].
- Gaussian noise reduction (3×3 kernel) and LAB-space CLAHE contrast enhancement (`clip_limit = 2.0`).
- Integrated modular **DullRazor hair removal algorithm** (morphological Black Hat + Telea fast-marching inpainting).
- 6-stage progressive gallery with side-by-side Before-and-After view and high-res PNG download option.

### Phase 5 & 6: U-Net Architecture & Model Training
- Lightweight Encoder-Decoder U-Net with skip connections (7,771,873 total parameters).
- Custom metrics: **Dice Similarity Coefficient** (`dice_coef`) & **Intersection over Union** (`iou_coef`).
- Combined **Dice + Binary Cross-Entropy Loss** (`dice_bce_loss`).
- Trained on paired dermoscopic images and saved best model checkpoint to `models/unet_best.keras` (93.5 MB).

### Phase 7 & 8: Segmentation Inference & Empirical Evaluation
- Real-time convolutional inference on uploaded and benchmark dermoscopic images.
- 4-panel visual comparison: **Preprocessed Input**, **Ground Truth Mask** (when available), **U-Net Predicted Mask**, and **Translucent Green Mask Overlay**.
- Empirical test evaluation results on 25 verified benchmark test samples (`outputs/unet_evaluation.txt`):
  - **Mean Dice Coefficient (F1)**: **73.57%**
  - **Mean Intersection over Union (IoU)**: **61.44%**
  - **Mean Pixel Accuracy**: **86.45%**

### Phase 9: Unified Interactive Web Application
- Persistent left-side sidebar navigation across all 7 functional modules.
- Shared Streamlit session state: One uploaded image automatically flows through Quality Analysis, Preprocessing, and U-Net Segmentation without requiring re-upload.
- Local audit log history persistence with CSV download capability.

---

## 6. How to Run & Demonstrate (Commands)

### 1. Install Dependencies
```bash
python -m pip install -r requirements.txt
```

### 2. Launch the Streamlit Web Application
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

### 3. Verify Backend Computer Vision Pipelines (Standalone Scripts)
```bash
# Verify Image Quality Analysis
python src/preprocessing/image_quality.py

# Verify Preprocessing Stages
python src/preprocessing/preprocess_images.py

# Verify U-Net Architecture
python src/models/unet.py

# Run U-Net Evaluation
python src/evaluation/evaluate_unet.py

# Generate 4-Panel Visualization Figures
python src/evaluation/visualize_segmentation.py
```

---

## 7. Next Implementation Phase (Remaining 50%)
The second half of the project will implement:
1. **EfficientNet Classification Model**: Deep feature extraction and multi-class diagnosis classification across all 7 HAM10000 categories.
2. **Class Imbalance Handling**: Focal Loss, class-weighting, and augmentation strategies for underrepresented classes (df, vasc, akiec).
3. **Grad-CAM Explainability**: Visualizing attention heatmaps for model interpretability.
4. **Melanoma Risk Screening Logic**: Rule-based & probabilistic preliminary risk categorization (Low, Moderate, High Risk).
5. **Clinical Report Export**: Automated PDF report generation with lesion metadata, segmentation boundaries, classification probabilities, and Grad-CAM overlays.
