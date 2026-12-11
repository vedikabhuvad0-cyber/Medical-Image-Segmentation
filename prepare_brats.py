
import os
import glob
import random
import nibabel as nib
import numpy as np

DATA_DIR = "brats_multimodal/BraTS2021_Training_Data"
OUTPUT_DIR = "outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

patients = sorted(glob.glob(os.path.join(DATA_DIR, "BraTS2021_*")))
random.seed(42)
random.shuffle(patients)

train_patients = patients[:40]
test_patients = patients[40:]


def process_patients(patient_list):
    images = []
    masks = []

    for patient in patient_list:
        files = glob.glob(os.path.join(patient, "*.nii.gz"))

        volumes = {}

        for modality in ["flair", "t1", "t1ce", "t2"]:
            path = next(f for f in files if f.endswith(f"_{modality}.nii.gz"))
            volume = nib.load(path).get_fdata().astype(np.float32)

            nonzero = volume != 0
            mean = volume[nonzero].mean()
            std = volume[nonzero].std()

            volume[nonzero] = (volume[nonzero] - mean) / (std + 1e-8)
            volume[~nonzero] = 0

            volumes[modality] = volume

        seg_path = next(f for f in files if f.endswith("_seg.nii.gz"))
        mask_volume = nib.load(seg_path).get_fdata().astype(np.uint8)

        tumor_slices = [
            z for z in range(mask_volume.shape[2])
            if np.any(mask_volume[:, :, z] > 0)
        ]

        selected = np.linspace(
            0, len(tumor_slices) - 1, 5, dtype=int
        )

        for index in selected:
            z = tumor_slices[index]

            image = np.stack([
                volumes["flair"][:, :, z],
                volumes["t1"][:, :, z],
                volumes["t1ce"][:, :, z],
                volumes["t2"][:, :, z]
            ])

            mask = mask_volume[:, :, z].copy()
            mask[mask == 4] = 3

            images.append(image)
            masks.append(mask)

        print("Processed:", os.path.basename(patient))

    return np.array(images, dtype=np.float32), np.array(masks, dtype=np.uint8)


train_images, train_masks = process_patients(train_patients)
test_images, test_masks = process_patients(test_patients)

np.savez_compressed(
    os.path.join(OUTPUT_DIR, "brats_train.npz"),
    images=train_images,
    masks=train_masks
)

np.savez_compressed(
    os.path.join(OUTPUT_DIR, "brats_test.npz"),
    images=test_images,
    masks=test_masks
)

print("Training samples:", len(train_images))
print("Testing samples:", len(test_images))
print("Input shape:", train_images.shape)
print("Mask classes:", np.unique(train_masks))
print("Preprocessing completed!")
