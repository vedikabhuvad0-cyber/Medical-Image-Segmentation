
import glob
import os
import random
import json

# Find all H5 files
files = glob.glob("dataset/**/*.h5", recursive=True)

# Shuffle dataset
random.seed(42)
random.shuffle(files)

# Split dataset
split_index = int(0.8 * len(files))

train_files = files[:split_index]
test_files = files[split_index:]

# Create output folders
os.makedirs("outputs", exist_ok=True)

# Save file lists
with open("outputs/train_files.json", "w") as f:
    json.dump(train_files, f, indent=4)

with open("outputs/test_files.json", "w") as f:
    json.dump(test_files, f, indent=4)

print("Dataset Split Completed!")
print("Total files:", len(files))
print("Training files:", len(train_files))
print("Testing files:", len(test_files))
