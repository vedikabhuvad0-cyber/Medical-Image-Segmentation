import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.brats_loader import get_brats_loaders
from models.unet_model import UNet

print("Training started...")

device = torch.device("cpu")

train_loader, test_loader = get_brats_loaders(batch_size=2)

model = UNet(in_channels=4, out_channels=4).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

model.train()

for epoch in range(1):
    total_loss = 0

    for batch_index, (images, masks) in enumerate(train_loader):
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        print(f"Batch {batch_index + 1}/{len(train_loader)}")

    print("Epoch:", epoch + 1)
    print("Training Loss:", total_loss / len(train_loader))

os.makedirs("models", exist_ok=True)

torch.save(model.state_dict(), "models/brats_unet_model.pth")

print("BraTS model training completed!")