import h5py
import glob
import matplotlib.pyplot as plt

files = glob.glob("dataset/**/*.h5", recursive=True)

file = h5py.File(files[0], "r")

image = file["x"][:]
mask = file["y"][:]

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(image, cmap="gray")
plt.title("Original MRI Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(mask, cmap="jet")
plt.title("Ground Truth Segmentation Mask")
plt.axis("off")

plt.show()

file.close()