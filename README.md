
# Medical Image Segmentation Dashboard with Uncertainty Visualization

## Project Overview
This project demonstrates medical image segmentation using a U-Net deep learning model and Monte Carlo Dropout for uncertainty visualization.

## Technologies Used
- Python
- PyTorch
- NumPy
- OpenCV
- Streamlit
- Matplotlib
- HDF5

## Dataset
The project uses 2D MRI images and segmentation masks stored in HDF5 format.

## Model
A U-Net architecture is used for multi-class image segmentation.

## Uncertainty Visualization
Monte Carlo Dropout is used with 10 forward passes to estimate prediction uncertainty.

## Dashboard Features
- Original MRI image
- Predicted segmentation mask
- Ground truth mask
- Uncertainty heatmap
- Interactive uncertainty threshold
- Low-confidence region highlighting

## Evaluation
The model is evaluated using the Dice coefficient.

## Disclaimer
This project is developed for academic and educational purposes only. It is not intended for clinical diagnosis.
