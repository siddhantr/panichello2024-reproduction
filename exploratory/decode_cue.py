
import numpy as np
import matplotlib.pyplot as plt

from scipy.io import loadmat
from scipy.ndimage import uniform_filter1d
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score
)

# ==========================================
# 1. LOAD DATA
# ==========================================
data = loadmat("210921.mat")

spks = data["spks"].astype(np.float32)
tc = data["tc"].ravel()
cue = data["cueAngIdx"].ravel().astype(int)

print("Raw spike shape:", spks.shape)

# Shape: trials x time bins x neurons
n_trials, n_bins, n_neurons = spks.shape

# ==========================================
# 2. SMOOTH SPIKES: 100 ms BOXCAR
# ==========================================
rates = uniform_filter1d(
    spks,
    size=100,
    axis=1,
    mode="nearest"
) * 1000.0

# Sample every 10 ms
rates = rates[:, ::10, :]
time = tc[::10]

# Keep 500-1400 ms after cue onset
time_mask = (time >= 500) & (time <= 1400)

rates = rates[:, time_mask, :]
decode_times = time[time_mask]

print("Smoothed data shape:", rates.shape)
print("Number of time points:", len(decode_times))

# ==========================================
# 3. SELECT CUES 1 AND 5
# ==========================================
trial_mask = np.isin(cue, [1, 5])

X_all = rates[trial_mask]
selected_cues = cue[trial_mask]

# Encode cue 1 -> 0, cue 5 -> 1
y = (selected_cues == 5).astype(int)

print("Selected trials:", len(y))
print("Cue 1 trials:", np.sum(y == 0))
print("Cue 5 trials:", np.sum(y == 1))
print("Neurons:", n_neurons)

# ==========================================
# 4. LEAVE-ONE-OUT CROSS-VALIDATION
# ==========================================
loo = LeaveOneOut()

accuracy = []
balanced_accuracy = []

for j, t in enumerate(decode_times):

    # Matrix: trials x neurons at this time point
    X_t = X_all[:, j, :]

    predictions = np.zeros(len(y), dtype=int)

    for train_idx, test_idx in loo.split(X_t):

        X_train = X_t[train_idx]
        X_test = X_t[test_idx]
        y_train = y[train_idx]

        # Normalize using training trials only
        scaler = StandardScaler()

        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        # Fit logistic regression
        clf = LogisticRegression(
            solver="liblinear",
            C=1.0,
            max_iter=2000
        )

        clf.fit(X_train, y_train)

        # Predict the held-out trial
        predictions[test_idx] = clf.predict(X_test)

    # Score all held-out predictions at this time point
    accuracy.append(
        accuracy_score(y, predictions)
    )

    balanced_accuracy.append(
        balanced_accuracy_score(y, predictions)
    )

    if j % 10 == 0:
        print(f"Completed time point: {t:.1f} ms")

accuracy = np.array(accuracy)
balanced_accuracy = np.array(balanced_accuracy)

# ==========================================
# 5. PLOT DECODING ACCURACY
# ==========================================
plt.figure(figsize=(11, 5))

plt.plot(
    decode_times,
    accuracy,
    label="Accuracy",
    linewidth=1.5
)

plt.plot(
    decode_times,
    balanced_accuracy,
    label="Balanced accuracy",
    linewidth=1.5
)

plt.axhline(
    0.5,
    color="black",
    linestyle="--",
    alpha=0.7,
    label="50% reference"
)

plt.xlabel("Time after cue onset (ms)")
plt.ylabel("Cross-validated decoding score")
plt.title("Cue 1 vs Cue 5 | 100 ms smoothing")
plt.legend()
plt.tight_layout()

plt.savefig("decode_cue_100ms.png", dpi=150)
plt.show()

# ==========================================
# 6. SAVE RESULTS
# ==========================================
np.savez(
    "decode_cue_100ms_results.npz",
    time=decode_times,
    accuracy=accuracy,
    balanced_accuracy=balanced_accuracy
)

print("\nFinished!")
print("Mean accuracy:", accuracy.mean())
print("Mean balanced accuracy:", balanced_accuracy.mean())
print("Saved plot: decode_cue_100ms.png")
print("Saved scores: decode_cue_100ms_results.npz")

