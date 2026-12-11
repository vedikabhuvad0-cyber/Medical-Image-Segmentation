
import h5py
import json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class MedicalDataset(Dataset):

    def __init__(self, json_file):
        with open(json_file, "r") as f:
            self.files = json.load(f)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        path = self.files[index]

        with h5py.File(path, "r") as f:
            image = f["x"][:]
            mask = f["y"][:]

        image = image.astype(np.float32)
        image = (image - image.mean()) / (image.std() + 1e-8)

        mask = mask.astype(np.int64)
        mask = mask // 50

        image = torch.from_numpy(image).unsqueeze(0)
        mask = torch.from_numpy(mask)

        return image, mask


def get_data_loaders(batch_size=2):

    train_dataset = MedicalDataset("outputs/train_files.json")
    test_dataset = MedicalDataset("outputs/test_files.json")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    return train_loader, test_loader


if __name__ == "__main__":

    train_loader, test_loader = get_data_loaders()

    images, masks = next(iter(train_loader))

    print("Data Loader Working!")
    print("Image batch shape:", images.shape)
    print("Mask batch shape:", masks.shape)
    print("Mask classes:", torch.unique(masks))
