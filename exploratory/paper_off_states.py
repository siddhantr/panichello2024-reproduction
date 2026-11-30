
import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt

from scipy.ndimage import uniform_filter1d
from sklearn.linear_model import LogisticRegression

# =========================================================
# Settings
# =========================================================
FILE = "210921.mat"
N_SHUFFLES = 50
MIN_OFF_POINTS = 5
RNG = np.random.default_rng(42)

# =========================================================
# Load session
# =========================================================
data = sio.loadmat(FILE)

spks = data["spks"].astype(float)
cue = data["cueAngIdx"].ravel().astype(int)
is_corr = data["isCorr"].ravel().astype(bool)
tc = data["tc"].ravel()

# Paper: exclude incorrect behavioral trials
valid = is_corr & np.isin(cue, [1, 5])
spks = spks[valid]
cue = cue[valid]

# 100 ms boxcar, sampled every 10 ms
rates = uniform_filter1d(
    spks, size=100, axis=1, mode="nearest"
) * 1000.0

rates = rates[:, ::10, :]
times = tc[::10]

# For state labels, include cue and delay epochs.
# The session data end at about 1450 ms after cue onset.
epoch = (times >= 0) & (times <= 1400)
rates = rates[:, epoch, :]
times = times[epoch]

# Cue 1 versus opposite cue 5
y = (cue == 5).astype(int)
n_trials, n_times, n_neurons = rates.shape

print("Correct cue-1/cue-5 trials:", n_trials)
print("Cue 1:", np.sum(y == 0), "| Cue 5:", np.sum(y == 1))
print("Neurons:", n_neurons, "| Time points:", n_times)

# Z-score firing rates across trials separately for each neuron/time.
# This mirrors the paper's stated preprocessing.
mu = rates.mean(axis=0, keepdims=True)
sd = rates.std(axis=0, keepdims=True)
sd[sd == 0] = 1.0
rates_z = (rates - mu) / sd

# =========================================================
# Helpers
# =========================================================
def fit_logistic(X_train, y_train, X_test):
    model = LogisticRegression(
        solver="liblinear",
        max_iter=2000
    )
    model.fit(X_train, y_train)
    return model.predict_proba(X_test)[0, 1]


def balance_training_indices(y_train):
    i0 = np.flatnonzero(y_train == 0)
    i1 = np.flatnonzero(y_train == 1)
    n = min(len(i0), len(i1))

    if n == 0:
        return np.array([], dtype=int)

    return np.concatenate([
        RNG.choice(i0, n, replace=False),
        RNG.choice(i1, n, replace=False)
    ])


# =========================================================
# Trial-specific true confidence and shuffled null traces
# =========================================================
real_conf = np.full((n_trials, n_times), np.nan)
null_conf = np.full(
    (n_trials, n_times, N_SHUFFLES), np.nan
)

for ti in range(n_times):
    X_t = rates_z[:, ti, :]

    for test_i in range(n_trials):
        train_idx = np.arange(n_trials) != test_i
        X_train_all = X_t[train_idx]
        y_train_all = y[train_idx]
        X_test = X_t[[test_i]]

        # Balance training classes, as described in the paper
        chosen = balance_training_indices(y_train_all)
        X_train = X_train_all[chosen]
        y_train = y_train_all[chosen]

        # Fit true-label classifier
        p = fit_logistic(X_train, y_train, X_test)
        real_conf[test_i, ti] = p if y[test_i] == 1 else 1 - p

        # Null classifiers: shuffle training labels on each repetition
        for s in range(N_SHUFFLES):
            y_shuffled = RNG.permutation(y_train)
            p_null = fit_logistic(X_train, y_shuffled, X_test)

            null_conf[test_i, ti, s] = (
                p_null if y[test_i] == 1 else 1 - p_null
            )

    print(f"Finished {ti + 1}/{n_times} time points")

# =========================================================
# Trial-specific z-score traces
# =========================================================
null_mu = null_conf.mean(axis=2)
null_sd = null_conf.std(axis=2, ddof=1)

z_trial = (
    (real_conf - null_mu) /
    np.maximum(null_sd, 1e-8)
)

# =========================================================
# On candidates: z > 1.96, then cluster-mass correction
# Off candidates: pointwise p > 0.20 for >= 5 points
#
# Important:
# The paper specifies a cluster-mass randomization test for On
# states. The exact cluster-null implementation must be verified
# before treating these labels as a complete reproduction.
# =========================================================
on_state = np.zeros((n_trials, n_times), dtype=bool)
off_state = np.zeros((n_trials, n_times), dtype=bool)

# Empirical one-sided pointwise p-values from the 50 null values.
# +1 correction prevents a p-value of exactly zero.
p_trial = (
    1 + np.sum(null_conf >= real_conf[:, :, None], axis=2)
) / (N_SHUFFLES + 1)

for k in range(n_trials):
    # Candidate On clusters are only points above z = 1.96.
    # Cluster correction is intentionally not approximated here.
    # We'll implement the temporal randomization test next.

    candidate_off = p_trial[k] > 0.20
    i = 0

    while i < n_times:
        if candidate_off[i]:
            j = i
            while j < n_times and candidate_off[j]:
                j += 1

            if j - i >= MIN_OFF_POINTS:
                off_state[k, i:j] = True

            i = j
        else:
            i += 1

# =========================================================
# Save trial-level results
# =========================================================
np.savez(
    "paper_off_states_intermediate.npz",
    times=times,
    cue=cue,
    real_confidence=real_conf,
    null_confidence=null_conf,
    z_score=z_trial,
    pointwise_p=p_trial,
    on_candidate=(z_trial > 1.96),
    off_state=off_state
)

# Plot an example trial, not the average across trials
example = 0

fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

axes[0].plot(times, real_conf[example], label="True confidence")
axes[0].plot(
    times, null_mu[example],
    label="Mean shuffled confidence"
)
axes[0].set_ylabel("Confidence")
axes[0].legend()

axes[1].plot(times, z_trial[example])
axes[1].axhline(1.96, linestyle="--", label="z = 1.96")
axes[1].set_ylabel("Trial-specific z")
axes[1].legend()

axes[2].plot(times, p_trial[example])
axes[2].axhline(0.20, linestyle="--", label="p = 0.20")
axes[2].fill_between(
    times, 0, 1,
    where=off_state[example],
    alpha=0.2,
    transform=axes[2].get_xaxis_transform(),
    label="Candidate Off"
)
axes[2].set_ylabel("Pointwise p")
axes[2].set_xlabel("Time from cue onset (ms)")
axes[2].legend()

plt.tight_layout()
plt.savefig("paper_off_states_intermediate.png", dpi=160)
plt.show()

print("Saved trial-level intermediate results.")
print("These are not final paper-reproduction state labels yet.")

