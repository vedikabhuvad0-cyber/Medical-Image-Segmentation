
import streamlit as st
import torch
import numpy as np
import matplotlib.pyplot as plt
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.unet_model import UNet
from data_loader import MedicalDataset

st.set_page_config(page_title="Medical Image Segmentation Dashboard", layout="wide")

st.title("Medical Image Segmentation Dashboard")
st.write("U-Net Segmentation with MC Dropout Uncertainty Visualization")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@st.cache_resource
def load_model():
    model = UNet(in_channels=1, out_channels=4).to(device)
    model.load_state_dict(
        torch.load(os.path.join(ROOT, "models", "unet_model.pth"), map_location=device)
    )
    model.eval()
    return model

@st.cache_resource
def load_dataset():
    return MedicalDataset(os.path.join(ROOT, "outputs", "test_files.json"))

model = load_model()
dataset = load_dataset()

slice_index = st.selectbox(
    "Select MRI Image",
    range(len(dataset))
)

threshold = st.slider(
    "Uncertainty Threshold",
    min_value=0.0,
    max_value=1.0,
    value=0.5,
    step=0.05
)

image, ground_truth = dataset[slice_index]
input_image = image.unsqueeze(0).to(device)

predictions = []

with torch.no_grad():
    for _ in range(10):
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout2d):
                module.train()

        output = model(input_image)
        probability = torch.softmax(output, dim=1)
        predictions.append(probability.cpu().numpy())

model.eval()

predictions = np.array(predictions)
mean_prediction = predictions.mean(axis=0)
uncertainty = predictions.var(axis=0).mean(axis=1)[0]
predicted_mask = mean_prediction.argmax(axis=1)[0]

uncertainty = uncertainty / (uncertainty.max() + 1e-8)
low_confidence = uncertainty >= threshold

st.subheader("Segmentation Results")

col1, col2 = st.columns(2)

with col1:
    st.image(image.squeeze().numpy(), caption="Original MRI", clamp=True)

with col2:
    st.image(predicted_mask.astype(np.uint8), caption="Predicted Segmentation")

col3, col4 = st.columns(2)

with col3:
    st.image(ground_truth.numpy().astype(np.uint8), caption="Ground Truth Mask")

with col4:
    fig, ax = plt.subplots()
    ax.imshow(uncertainty, cmap="hot", vmin=0, vmax=1)
    ax.set_title("Uncertainty Heatmap")
    ax.axis("off")
    st.pyplot(fig)
    plt.close(fig)

st.subheader("Low-Confidence Regions")

fig, ax = plt.subplots()
ax.imshow(image.squeeze().numpy(), cmap="gray")
ax.imshow(np.ma.masked_where(~low_confidence, low_confidence), cmap="autumn", alpha=0.6)
ax.axis("off")
st.pyplot(fig)
plt.close(fig)

st.write("MC Dropout Forward Passes: 10")
st.write("Uncertainty Threshold:", threshold)
st.write("Highlighted pixels:", int(low_confidence.sum()))

st.caption("Research and educational demonstration only. Not for clinical diagnosis.")
