import os
import sys
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.brats_loader import get_brats_loaders
from models.unet_model import UNet

device = torch.device("cpu")

_, test_loader = get_brats_loaders(batch_size=2)

model = UNet(in_channels=4, out_channels=4).to(device)
model.load_state_dict(torch.load(
    "models/brats_unet_model.pth",
    map_location=device
))

model.eval()

dice_scores = [[], [], [], []]

with torch.no_grad():
    for images, masks in test_loader:
        images = images.to(device)
        masks = masks.to(device)

        outputs = model(images)
        predictions = torch.argmax(outputs, dim=1)

        for cls in range(4):
            pred = (predictions == cls)
            target = (masks == cls)

            intersection = (pred & target).sum().item()
            total = pred.sum().item() + target.sum().item()

            dice = (2 * intersection + 1e-8) / (total + 1e-8)
            dice_scores[cls].append(dice)

print("\nBraTS Evaluation Results")

for cls in range(4):
    print(
        f"Class {cls} Dice Score:",
        round(float(np.mean(dice_scores[cls])), 4)
    )

all_scores = [
    score
    for scores in dice_scores[1:]
    for score in scores
]

print("Mean Tumor Dice Score:", round(float(np.mean(all_scores)), 4))
print("Evaluation completed!")