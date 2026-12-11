
import h5py
import glob
import numpy as np

files = glob.glob("dataset/**/*.h5", recursive=True)

total = 0
with_mask = 0
without_mask = 0

for path in files:
    with h5py.File(path, "r") as f:
        mask = f["y"][:]
        total += 1

        if np.any(mask > 0):
            with_mask += 1
        else:
            without_mask += 1

print("Total H5 files:", total)
print("Files containing segmentation:", with_mask)
print("Files without segmentation:", without_mask)
