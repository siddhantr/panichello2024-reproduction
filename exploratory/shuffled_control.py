
import numpy as np
import matplotlib.pyplot as plt

from scipy.io import loadmat
from scipy.ndimage import uniform_filter1d
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score

# ================================================
# SETTINGS
# ================================================
N_PERMUTATIONS = 100
RANDOM_SEED = 42
C_REG = 0.01
N_FOLDS = 5

rng = np.random.default_rng(RANDOM_SEED)

# ================================================
# 1. LOAD DATA AND SMOOTH SPIKES
# ================================================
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

rates = rates[:, ::10, :]
time = tc[::10]

# Same cue pair as our previous experiments
trial_mask = np.isin(cue, [1, 5])
X = rates[trial_mask]
y = (cue[trial_mask] == 5).astype(int)

# Window centers: 600 to 1300 ms
centers = time[(time >= 600) & (time <= 1300)]

print("Selected trials:", len(y))
print("Cue 1:", np.sum(y == 0), "| Cue 5:", np.sum(y == 1))
print("Time centers:", len(centers))

# ================================================
# 2. FIX FOLDS INDEPENDENTLY OF LABELS
# ================================================
# Same trial splits for real and shuffled labels.
cv = KFold(
    n_splits=N_FOLDS,
    shuffle=True,
    random_state=RANDOM_SEED
)
splits = list(cv.split(np.arange(len(y))))

# ================================================
# 3. FEATURES AND CLASSIFIER
# ================================================
def get_features(X, center_idx, n_samples):
    """Extract instantaneous or centered temporal features."""
    if n_samples == 1:
        return X[:, center_idx, :]

    half = n_samples // 2
    window = X[:, center_idx-half:center_idx+half+1, :]
    return window.reshape(len(X), -1)


def score_at_time(features, labels):
    """Balanced accuracy from out-of-fold predictions."""
    pred = np.zeros(len(labels), dtype=int)

    for train_idx, test_idx in splits:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(features[train_idx])
        X_test = scaler.transform(features[test_idx])

        model = LogisticRegression(
            solver="liblinear",
            C=C_REG,
            max_iter=3000
        )

        model.fit(X_train, labels[train_idx])
        pred[test_idx] = model.predict(X_test)

    return balanced_accuracy_score(labels, pred)


models = {
    "Instantaneous": 1,
    "100 ms window": 11,
    "200 ms window": 21
}

# Convert center times to indices in the sampled time vector
center_indices = [int(np.argmin(np.abs(time - t))) for t in centers]

# ================================================
# 4. OBSERVED BALANCED ACCURACY
# ================================================
observed = {name: [] for name in models}

for j, center_idx in enumerate(center_indices):
    for name, n_samples in models.items():
        features = get_features(X, center_idx, n_samples)
        observed[name].append(score_at_time(features, y))

    if j % 10 == 0:
        print(f"Observed scores: {j+1}/{len(centers)}")

observed = {k: np.asarray(v) for k, v in observed.items()}

# ================================================
# 5. SHUFFLED-LABEL NULL DISTRIBUTIONS
# ================================================
null = {
    name: np.zeros((N_PERMUTATIONS, len(centers)))
    for name in models
}

for p in range(N_PERMUTATIONS):
    # Permute labels across trials, preserving class counts
    y_shuffled = rng.permutation(y)

    for j, center_idx in enumerate(center_indices):
        for name, n_samples in models.items():
            features = get_features(X, center_idx, n_samples)
            null[name][p, j] = score_at_time(
                features, y_shuffled
            )

    if (p + 1) % 10 == 0:
        print(f"Permutations: {p+1}/{N_PERMUTATIONS}")

# ================================================
# 6. PLOT REAL SCORES AND POINTWISE NULL BANDS
# ================================================
fig, axes = plt.subplots(3, 1, figsize=(11, 12), sharex=True)

for ax, (name, _) in zip(axes, models.items()):
    null_mean = null[name].mean(axis=0)
    low = np.percentile(null[name], 2.5, axis=0)
    high = np.percentile(null[name], 97.5, axis=0)

    ax.fill_between(
        centers, low, high, alpha=0.2,
        label="Pointwise 95% shuffled range"
    )
    ax.plot(centers, null_mean, "--", label="Shuffled mean")
    ax.plot(centers, observed[name], label="Real labels")

    ax.axhline(0.5, color="black", linestyle=":", alpha=0.6)
    ax.set_ylabel("Balanced accuracy")
    ax.set_title(name)
    ax.legend()

axes[-1].set_xlabel("Window center after cue onset (ms)")
fig.suptitle("Real vs shuffled-label decoding", y=1.01)
plt.tight_layout()
plt.savefig("shuffled_control.png", dpi=150)
plt.show()

# ================================================
# 7. SUMMARY AND MAX-OVER-TIME PERMUTATION TEST
# ================================================
print("\nMean balanced accuracy across centers:")
for name in models:
    obs_mean = observed[name].mean()
    null_means = null[name].mean(axis=1)

    # Permutation test for mean score across time
    p_mean = (
        1 + np.sum(null_means >= obs_mean)
    ) / (N_PERMUTATIONS + 1)

    # Correct for inspecting many time centers:
    # compare the maximum observed score with shuffled maxima
    obs_max = observed[name].max()
    null_max = null[name].max(axis=1)

    p_max = (
        1 + np.sum(null_max >= obs_max)
    ) / (N_PERMUTATIONS + 1)

    print(
        f"{name}: observed mean={obs_mean:.4f}, "
        f"null mean={null_means.mean():.4f}, "
        f"p_mean={p_mean:.4f}, "
        f"max-over-time p={p_max:.4f}"
    )

np.savez(
    "shuffled_control_results.npz",
    time=centers,
    **{f"observed_{k}": v for k, v in observed.items()},
    **{f"null_{k}": v for k, v in null.items()}
)

print("\nSaved shuffled_control.png")
print("Saved shuffled_control_results.npz")

