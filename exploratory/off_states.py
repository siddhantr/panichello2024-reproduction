
import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt

from scipy.ndimage import uniform_filter1d
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# -------------------------
# Settings
# -------------------------
FILE = "210921.mat"
N_SHUFFLES = 50
RNG = np.random.default_rng(42)

# -------------------------
# Load data
# -------------------------
data = sio.loadmat(FILE)

spks = data["spks"]       # trials x time x neurons
cue = data["cueAngIdx"].ravel()
tc = data["tc"].ravel()

# Smooth with a 100 ms boxcar and sample every 10 ms
rates = uniform_filter1d(
    spks.astype(float),
    size=100,
    axis=1,
    mode="nearest"
) * 1000

rates = rates[:, ::10, :]
times = tc[::10]

# Cue 1 vs cue 5
keep = np.isin(cue, [1, 5])
X_all = rates[keep]
y_all = (cue[keep] == 5).astype(int)
trial_times = times

# Delay period for this initial test
time_mask = (trial_times >= 500) & (trial_times <= 1400)
X_all = X_all[:, time_mask, :]
trial_times = trial_times[time_mask]

n_trials, n_times, n_neurons = X_all.shape

print("Trials:", n_trials)
print("Neurons:", n_neurons)
print("Time points:", n_times)

# -------------------------
# LOO decoding and null
# -------------------------
real_conf = np.full((n_trials, n_times), np.nan)
null_conf = np.full(
    (n_trials, n_times, N_SHUFFLES), np.nan
)

for ti in range(n_times):
    X_t = X_all[:, ti, :]

    for test_i in range(n_trials):
        train_idx = np.arange(n_trials) != test_i

        X_train = X_t[train_idx]
        y_train = y_all[train_idx]
        X_test = X_t[[test_i]]

        # Balance training classes by subsampling
        class0 = np.where(y_train == 0)[0]
        class1 = np.where(y_train == 1)[0]
        n_each = min(len(class0), len(class1))

        chosen0 = RNG.choice(class0, n_each, replace=False)
        chosen1 = RNG.choice(class1, n_each, replace=False)
        chosen = np.concatenate([chosen0, chosen1])

        X_bal = X_train[chosen]
        y_bal = y_train[chosen]

        scaler = StandardScaler()
        X_bal_s = scaler.fit_transform(X_bal)
        X_test_s = scaler.transform(X_test)

        model = LogisticRegression(
            solver="liblinear",
            C=1.0,
            max_iter=2000
        )
        model.fit(X_bal_s, y_bal)

        p = model.predict_proba(X_test_s)[0, 1]
        real_conf[test_i, ti] = (
            p if y_all[test_i] == 1 else 1 - p
        )

        # Shuffle training labels, keeping class counts fixed
        for s in range(N_SHUFFLES):
            y_shuf = RNG.permutation(y_bal)

            null_model = LogisticRegression(
                solver="liblinear",
                C=1.0,
                max_iter=2000
            )
            null_model.fit(X_bal_s, y_shuf)

            p_null = null_model.predict_proba(X_test_s)[0, 1]
            null_conf[test_i, ti, s] = (
                p_null if y_all[test_i] == 1 else 1 - p_null
            )

    print(f"Finished time {ti + 1}/{n_times}")

# -------------------------
# Average confidence across trials
# -------------------------
real_mean = np.nanmean(real_conf, axis=0)
null_mean = np.nanmean(null_conf, axis=(0, 2))
null_sd = np.nanstd(null_conf, axis=(0, 2), ddof=1)

z_score = (real_mean - null_mean) / np.maximum(null_sd, 1e-8)

# One-sided randomisation p-values at each time point.
# Compare trial-averaged real confidence with trial-averaged
# shuffled confidence for each shuffle replicate.
null_mean_by_shuffle = np.nanmean(null_conf, axis=0)
null_mean_by_shuffle = np.nanmean(null_mean_by_shuffle, axis=0)

p_values = (
    1 + np.sum(null_mean_by_shuffle[:, None] >= real_mean[None, :], axis=0)
) / (N_SHUFFLES + 1)

# -------------------------
# Candidate Off intervals
# -------------------------
n_consecutive = 5
off_candidate = p_values > 0.20

off_state = np.zeros(n_times, dtype=bool)
i = 0
while i < n_times:
    if off_candidate[i]:
        j = i
        while j < n_times and off_candidate[j]:
            j += 1
        if j - i >= n_consecutive:
            off_state[i:j] = True
        i = j
    else:
        i += 1

print("\nCandidate Off intervals:")
i = 0
found = False
while i < n_times:
    if off_state[i]:
        j = i
        while j < n_times and off_state[j]:
            j += 1
        print(f"{trial_times[i]:.1f} to {trial_times[j-1]:.1f} ms")
        found = True
        i = j
    else:
        i += 1

if not found:
    print("No qualifying intervals found.")

# -------------------------
# Plot
# -------------------------
fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

axes[0].plot(trial_times, real_mean, label="Real confidence")
axes[0].plot(trial_times, null_mean, label="Null mean")
axes[0].set_ylabel("Confidence")
axes[0].legend()

axes[1].plot(trial_times, z_score)
axes[1].axhline(0.842, linestyle="--", label="z = 0.842 (normal approximation)")
axes[1].set_ylabel("z-score")
axes[1].legend()

axes[2].plot(trial_times, p_values)
axes[2].axhline(0.20, linestyle="--", label="p = 0.20")
axes[2].fill_between(
    trial_times, 0, 1, where=off_state,
    alpha=0.2, transform=axes[2].get_xaxis_transform(),
    label="Candidate Off"
)
axes[2].set_ylabel("Pointwise p-value")
axes[2].set_xlabel("Time from cue onset (ms)")
axes[2].legend()

plt.tight_layout()
plt.savefig("off_states.png", dpi=160)
plt.show()


