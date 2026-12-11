
import torch
import torch.nn as nn
import torch.optim as optim
import os

from data_loader import get_data_loaders
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.unet_model import UNet


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


train_loader, test_loader = get_data_loaders(batch_size=2)
train_loader.dataset.files = train_loader.dataset.files[:200]


model = UNet(in_channels=1, out_channels=4).to(device)


criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)


epochs = 1

for epoch in range(epochs):

    model.train()
    total_loss = 0

    for images, masks in train_loader:
        print("Processing batch...")

        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, masks)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(train_loader)

    print(
        f"Epoch [{epoch + 1}/{epochs}] "
        f"Training Loss: {average_loss:.4f}"
    )


os.makedirs("models", exist_ok=True)
torch.save(model.state_dict(), "models/unet_model.pth")

print("Training completed!")
print("Model saved successfully!")
