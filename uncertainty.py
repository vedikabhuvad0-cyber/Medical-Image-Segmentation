
import torch
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.unet_model import UNet
from data_loader import MedicalDataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dataset = MedicalDataset("outputs/test_files.json")
image, mask = dataset[0]

image = image.unsqueeze(0).to(device)

model = UNet(in_channels=1, out_channels=4).to(device)
model.load_state_dict(
    torch.load("models/unet_model.pth", map_location=device)
)

model.eval()

for module in model.modules():
    if isinstance(module, torch.nn.Dropout2d):
        module.train()

predictions = []

with torch.no_grad():
    for _ in range(10):
        output = model(image)
        probability = torch.softmax(output, dim=1)
        predictions.append(probability.cpu().numpy())

predictions = np.array(predictions)

mean_prediction = predictions.mean(axis=0)
uncertainty = predictions.var(axis=0).mean(axis=1)[0]
predicted_mask = mean_prediction.argmax(axis=1)[0]

plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.imshow(image.cpu().numpy()[0, 0], cmap="gray")
plt.title("Original MRI")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(predicted_mask, cmap="jet")
plt.title("Predicted Segmentation")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(uncertainty, cmap="hot")
plt.title("MC Dropout Uncertainty")
plt.colorbar()
plt.axis("off")

plt.tight_layout()
os.makedirs("outputs", exist_ok=True)
plt.savefig("outputs/uncertainty_map.png")
plt.show()

print("Uncertainty map saved successfully!")
print("Forward passes:", len(predictions))
