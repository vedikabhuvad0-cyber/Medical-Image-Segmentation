
import torch
import os
import sys

from data_loader import get_data_loaders

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.unet_model import UNet

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_, test_loader = get_data_loaders(batch_size=2)

model = UNet(in_channels=1, out_channels=4).to(device)
model.load_state_dict(
    torch.load("models/unet_model.pth", map_location=device)
)
model.eval()

intersection = torch.zeros(4)
pred_total = torch.zeros(4)
target_total = torch.zeros(4)

with torch.no_grad():
    for images, masks in test_loader:
        images = images.to(device)
        masks = masks.to(device)

        outputs = model(images)
        predictions = outputs.argmax(dim=1)

        for c in range(4):
            intersection[c] += ((predictions == c) & (masks == c)).sum().cpu()
            pred_total[c] += (predictions == c).sum().cpu()
            target_total[c] += (masks == c).sum().cpu()

dice_scores = (2 * intersection + 1e-8) / (pred_total + target_total + 1e-8)

print("Dice Scores:")
for c in range(1, 4):
    print(f"Class {c}: {dice_scores[c].item():.4f}")

print("Mean Dice Score:", dice_scores[1:4].mean().item())
