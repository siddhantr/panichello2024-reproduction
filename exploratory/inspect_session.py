from scipy.io import loadmat
import numpy as np

data = loadmat("210921.mat")

spks = data["spks"]
tc = data["tc"].ravel()
cue_idx = data["cueAngIdx"].ravel()
correct = data["isCorr"].ravel()

n_trials, n_time, n_neurons = spks.shape

print("=== SESSION SUMMARY ===")
print("Trials:", n_trials)
print("Time bins:", n_time)
print("Neurons:", n_neurons)
print("Time step (ms):", np.median(np.diff(tc)))

print("\n=== TRIAL COUNTS BY CUE ===")
for cue in np.unique(cue_idx):
    mask = cue_idx == cue
    print(
        f"Cue {int(cue)}: {mask.sum()} trials, "
        f"accuracy={correct[mask].mean():.3f}"
    )

print("\n=== FIRING RATES ===")
# Mean spike count per 1 ms bin, converted to Hz.
rates_hz = spks.mean(axis=(0, 1)) * 1000
print("Mean rate across neurons:", rates_hz.mean(), "Hz")
print("Median neuron rate:", np.median(rates_hz), "Hz")
print("10th-90th percentile:", np.percentile(rates_hz, [10, 90]))

# Population-averaged rate at each time point.
population_rate = spks.mean(axis=(0, 2)) * 1000

print("\n=== POPULATION RATE OVER TIME ===")
for start, end in [(-400, -100), (0, 200), (200, 500),
                   (500, 1000), (1000, 1400)]:
    mask = (tc >= start) & (tc < end)
    if mask.any():
        print(
            f"{start:>5} to {end:>4} ms: "
            f"{population_rate[mask].mean():.3f} Hz per neuron"
        )
