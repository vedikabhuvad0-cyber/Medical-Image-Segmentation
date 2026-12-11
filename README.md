# Multimodal Medical Image Segmentation Dashboard with Uncertainty Visualization

## Project Overview
This project presents an interactive medical image segmentation dashboard using deep learning. It uses the BraTS 2021 dataset to segment brain tumor regions from multimodal MRI images and visualize model uncertainty.

## Objectives
- Process multimodal MRI images.
- Implement a U-Net-based segmentation model.
- Predict brain tumor regions.
- Evaluate segmentation using Dice Score.
- Generate uncertainty maps using Monte Carlo Dropout.
- Highlight low-confidence regions through an interactive dashboard.

## Dataset
**BraTS 2021 Training Dataset**

The project uses four MRI modalities:
- FLAIR
- T1
- T1ce
- T2

Segmentation masks contain four classes:
- Background
- Necrotic and Non-Enhancing Tumor
- Edema
- Enhancing Tumor

## Technologies Used
- Python
- PyTorch
- NumPy
- NiBabel
- Matplotlib
- Streamlit
- U-Net
- Monte Carlo Dropout

## Model Training
- Model: U-Net
- Input Channels: 4
- Output Classes: 4
- Training Samples: 200
- Testing Samples: 50
- Epochs: 1
- Optimizer: Adam
- Loss Function: Cross Entropy Loss

## Evaluation Results

| Class | Dice Score |
|---|---:|
| Background | 0.9979 |
| Class 1 | 0.1487 |
| Class 2 | 0.5566 |
| Class 3 | 0.2800 |
| Mean Tumor Dice | **0.3284** |

## Dashboard Features
- Display of four MRI modalities.
- Predicted segmentation mask.
- Ground truth visualization.
- Uncertainty heatmap.
- Interactive uncertainty threshold.
- Low-confidence region highlighting.
- Monte Carlo Dropout with 10 forward passes.

## Project Structure
```text
Medical-Image-Segmentation/
│
├── app/
│   ├── prepare_brats.py
│   ├── brats_loader.py
│   ├── train_brats.py
│   ├── evaluate_brats.py
│   └── brats_dashboard.py
│
├── models/
│   ├── unet_model.py
│   └── brats_unet_model.pth
│
├── outputs/
│
└── README.md
```

## How to Run

### 1. Install Dependencies
```bash
pip install torch numpy nibabel matplotlib streamlit
```

### 2. Prepare Dataset
```bash
python app/prepare_brats.py
```

### 3. Train Model
```bash
python app/train_brats.py
```

### 4. Evaluate Model
```bash
python app/evaluate_brats.py
```

### 5. Run Dashboard
```bash
streamlit run app/brats_dashboard.py
```

## Future Scope
- Increase training epochs.
- Improve tumor segmentation accuracy.
- Use larger datasets.
- Explore advanced deep learning architectures.
- Improve uncertainty estimation.

## Disclaimer
This project is developed for academic and research purposes only. It is not clinically validated and must not be used for actual medical diagnosis.