
from scipy.io import loadmat
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d

# Load one recording session
data = loadmat("210921.mat")

spks = data["spks"].astype(np.float32)
tc = data["tc"].ravel()

print("Original spike data:", spks.shape)

# Smooth over 50 ms to estimate firing rate
# Each bin is 1 ms, and each entry is 0 or 1
window_ms = 50

rates = uniform_filter1d(
    spks,
    size=window_ms,
    axis=1,
    mode="nearest"
) * 1000.0

# Sample every 10 ms to reduce the number of time points
rates = rates[:, ::10, :]
time = tc[::10]

print("Smoothed firing rates:", rates.shape)
print("Time points:", len(time))
print("Mean population firing rate:",
      rates.mean(), "Hz")

# Average across trials and neurons
population_rate = rates.mean(axis=(0, 2))

plt.figure(figsize=(10, 4))
plt.plot(time, population_rate)
plt.axvline(0, linestyle="--", color="black", alpha=0.6)

plt.xlabel("Time (ms)")
plt.ylabel("Mean firing rate (Hz)")
plt.title("Population firing rate — session 210921")
plt.tight_layout()

plt.savefig("population_rate.png", dpi=150)
plt.show()

