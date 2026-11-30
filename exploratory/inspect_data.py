from scipy.io import loadmat
from pathlib import Path

files = sorted(Path(".").glob("*.mat"))

print("Number of MATLAB files:", len(files))

if not files:
    raise SystemExit("No .mat files found.")

path = files[0]
print(f"\nInspecting: {path}")
print(f"File size: {path.stat().st_size / 1e6:.2f} MB")

data = loadmat(path)

print("\nVariables:")
for key, value in data.items():
    if not key.startswith("__"):
        print(
            f"{key}: shape={getattr(value, 'shape', None)}, "
            f"type={type(value).__name__}"
        )
