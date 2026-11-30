
import numpy as np
import matplotlib.pyplot as plt

from scipy.io import loadmat
from scipy.ndimage import uniform_filter1d
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, balanced_accuracy_score

# ==================================================
# 1. Load data and calculate 100 ms smoothed rates
# ==================================================
data = loadmat("210921.mat")

spks = data["spks"].astype(np.float32)
tc = data["tc"].ravel()
cue = data["cueAngIdx"].ravel().astype(int)

rates = uniform_filter1d(
    spks,
    size=100,
    axis=1,
    mode="nearest"
) * 1000.0

# Sample every 10 ms
rates = rates[:, ::10, :]
time = tc[::10]

# Select cues 1 and 5
trial_mask = np.isin(cue, [1, 5])
X = rates[trial_mask]
y = (cue[trial_mask] == 5).astype(int)

# Restrict window centers so both windows remain within
# the 500-1400 ms memory-delay interval.
centers = time[(time >= 600) & (time <= 1300)]

print("Selected trials:", len(y))
print("Neurons:", X.shape[2])
print("Window centers:", len(centers))
print("Cue 1:", np.sum(y == 0), "| Cue 5:", np.sum(y == 1))

# ==================================================
# 2. Define cross-validation and model
# ==================================================
loo = LeaveOneOut()

def evaluate(X_features, y):
    """Leave-one-out prediction with training-only scaling."""
    predictions = np.zeros(len(y), dtype=int)

    for train_idx, test_idx in loo.split(X_features):
        X_train = X_features[train_idx]
        X_test = X_features[test_idx]
        y_train = y[train_idx]

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        # Stronger regularization for high-dimensional windows
        clf = LogisticRegression(
            solver="liblinear",
            C=0.01,
            max_iter=3000
        )

        clf.fit(X_train, y_train)
        predictions[test_idx] = clf.predict(X_test)

    return (
        accuracy_score(y, predictions),
        balanced_accuracy_score(y, predictions)
    )

# ==================================================
# 3. Decode at the center time point (instantaneous)
# ==================================================
results = {
    "instant": {"accuracy": [], "balanced": []},
    "100ms": {"accuracy": [], "balanced": []},
    "200ms": {"accuracy": [], "balanced": []}
}

dt_ms = 10

# 100 ms = 11 samples at 10 ms spacing.
# 200 ms = 21 samples at 10 ms spacing.
window_samples = {
    "100ms": 11,
    "200ms": 21
}

for j, center in enumerate(centers):
    center_idx = np.where(time == center)[0][0]

    # Instantaneous baseline: 135 features
    acc, bal = evaluate(X[:, center_idx, :], y)
    results["instant"]["accuracy"].append(acc)
    results["instant"]["balanced"].append(bal)

    # Sliding temporal windows, flattened into features
    for name, n_samples in window_samples.items():
        half = n_samples // 2
        start = center_idx - half
        end = center_idx + half + 1

        # Shape: trials x window time points x neurons
        window = X[:, start:end, :]

        # Flatten: trials x (time points * neurons)
        features = window.reshape(len(y), -1)

        acc, bal = evaluate(features, y)
        results[name]["accuracy"].append(acc)
        results[name]["balanced"].append(bal)

    if j % 10 == 0:
        print(f"Completed center: {center:.1f} ms")

# Convert results to arrays
for name in results:
    for metric in results[name]:
        results[name][metric] = np.array(results[name][metric])

# ==================================================
# 4. Plot ordinary accuracy
# ==================================================
plt.figure(figsize=(11, 5))

plt.plot(
    centers, results["instant"]["accuracy"],
    label="Instantaneous (135 features)"
)
plt.plot(
    centers, results["100ms"]["accuracy"],
    label="100 ms temporal window"
)
plt.plot(
    centers, results["200ms"]["accuracy"],
    label="200 ms temporal window"
)

plt.axhline(0.5, color="black", linestyle="--", alpha=0.6)
plt.xlabel("Window center after cue onset (ms)")
plt.ylabel("Leave-one-out accuracy")
plt.title("Cue 1 vs Cue 5 — Temporal-window decoding")
plt.legend()
plt.tight_layout()
plt.savefig("sliding_window_accuracy.png", dpi=150)
plt.show()

# ==================================================
# 5. Plot balanced accuracy
# ==================================================
plt.figure(figsize=(11, 5))

for name, label in [
    ("instant", "Instantaneous"),
    ("100ms", "100 ms window"),
    ("200ms", "200 ms window")
]:
    plt.plot(centers, results[name]["balanced"], label=label)

plt.axhline(0.5, color="black", linestyle="--", alpha=0.6)
plt.xlabel("Window center after cue onset (ms)")
plt.ylabel("Balanced accuracy")
plt.title("Cue 1 vs Cue 5 — Balanced temporal decoding")
plt.legend()
plt.tight_layout()
plt.savefig("sliding_window_balanced_accuracy.png", dpi=150)
plt.show()

# ==================================================
# 6. Save results
# ==================================================
np.savez(
    "sliding_window_results.npz",
    time=centers,
    **{
        f"{name}_{metric}": results[name][metric]
        for name in results
        for metric in results[name]
    }
)

print("\nMean scores across window centers:")
for name in results:
    print(
        name,
        "| accuracy =", round(results[name]["accuracy"].mean(), 4),
        "| balanced =", round(results[name]["balanced"].mean(), 4)
    )

print("Saved: sliding_window_accuracy.png")
print("Saved: sliding_window_balanced_accuracy.png")
print("Saved: sliding_window_results.npz")

