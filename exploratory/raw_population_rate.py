
from scipy.io import loadmat
import numpy as np
import matplotlib.pyplot as plt

# Load one recording session
data = loadmat("210921.mat")

spks = data["spks"].astype(np.float32)
tc = data["tc"].ravel()

# spks shape: (trials, time bins, neurons)
n_trials, n_time, n_neurons = spks.shape

# Average raw spike counts across trials and neurons
# Each time bin is 1 ms, so multiply by 1000 to obtain Hz
population_rate = spks.mean(axis=(0, 2)) * 1000.0

print("Trials:", n_trials)
print("Neurons:", n_neurons)
print("Time bins:", n_time)
print("Mean population firing rate:",
      population_rate.mean(), "Hz")

# Plot
plt.figure(figsize=(10, 4))
plt.plot(tc, population_rate, linewidth=0.8)

plt.axvline(
    0,
    linestyle="--",
    color="black",
    alpha=0.6,
    label="Cue onset"
)

plt.xlabel("Time relative to cue onset (ms)")
plt.ylabel("Mean population firing rate (Hz)")
plt.title("Raw mean population firing rate — session 210921")
plt.legend()
plt.tight_layout()

plt.savefig("raw_population_rate.png", dpi=150)
plt.show()

