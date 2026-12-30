import os
import numpy as np

DATA_DIR = "mit-bih-polysomnographic-database-1.0.0"

# Only .st- files
st_files = [f for f in os.listdir(DATA_DIR) if f.endswith(".st-")]
print("Found .st- files:", st_files[:5])

first_file = st_files[0]
file_path = os.path.join(DATA_DIR, first_file)

# Check file size
file_size = os.path.getsize(file_path)
print(f"File: {first_file}")
print(f"Size (bytes): {file_size}")

# Peek first 100 bytes
with open(file_path, "rb") as f:
    header = f.read(100)
print("First 100 bytes:", header)

# Optional: try loading as a raw NumPy array of floats
try:
    arr = np.fromfile(file_path, dtype=np.float32)  # or float64 if needed
    print("Array length (samples x channels):", arr.shape)
except Exception as e:
    print(f"Cannot load as float array: {e}")