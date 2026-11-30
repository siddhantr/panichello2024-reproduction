#!/usr/bin/env python3
"""
Reconstructed On/Off state analysis for Panichello et al. (2024).

Uses the authors' published clusterMassOneSampZ.m algorithm translated to Python.
The public repository does NOT include the full confidence-generation pipeline,
so classifier/null construction and the Off pointwise p-value remain reconstructions,
not a bit-for-bit reproduction of the authors' full MATLAB analysis.

Usage:
    python3 paper_states.py 210921.mat
Optional:
    python3 paper_states.py 210921.mat --shuffles 50 --seed 42
"""
import argparse
from pathlib import Path
import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d
from sklearn.linear_model import LogisticRegression

PAIRS = [(1, 5), (2, 6), (3, 7), (4, 8)]
Z_THRESHOLD = 1.96
OFF_P_THRESHOLD = 0.20
MIN_OFF_POINTS = 5


def runs(mask):
    """Contiguous True runs as (start, end), end exclusive."""
    edge = np.diff(np.r_[False, np.asarray(mask, dtype=bool), False].astype(int))
    return list(zip(np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)))


def author_cluster_mass(real, shuffled, threshold=Z_THRESHOLD):
    """
    Translation of clust/clusterMassOneSampZ.m.

    `real`: (time,)
    `shuffled`: (n_shuffles, time)

    Returns z, accepted positive clusters (start,end,mass,p), and null max masses.
    The author's MATLAB code uses abs(z)>1.96, maximum absolute cluster mass,
    sample standard deviation (ddof=1), and p=count(nullMass>=abs(mass))/nIter.
    """
    x = np.vstack([real, shuffled])
    n_rows = x.shape[0]
    shuff = x[1:]
    sd = np.std(shuff, axis=0, ddof=1)
    sd = np.maximum(sd, 1e-12)
    z = (x[0] - shuff.mean(axis=0)) / sd
    observed = [(a, b, float(np.sum(z[a:b])))
                for a, b in runs(np.abs(z) > threshold)]

    n_iter = n_rows - 1
    null_mass = np.zeros(n_iter, dtype=float)
    for i in range(n_iter):
        pseudo = x[i + 1]
        other = np.delete(x, i + 1, axis=0)
        sd0 = np.std(other, axis=0, ddof=1)
        sd0 = np.maximum(sd0, 1e-12)
        z0 = (pseudo - other.mean(axis=0)) / sd0
        masses = [float(np.sum(z0[a:b]))
                  for a, b in runs(np.abs(z0) > threshold)]
        null_mass[i] = max((abs(m) for m in masses), default=0.0)

    accepted = []
    for a, b, mass in observed:
        p = float(np.mean(null_mass >= abs(mass)))
        # On states are positive clusters only; negative clusters are
        # confidently incorrect, not On.
        if mass > 0 and p < 0.05:
            accepted.append((a, b, mass, p))
    return z, accepted, null_mass


def correct_class_probability(model, x_test, true_label):
    probabilities = model.predict_proba(x_test)[0]
    class_index = int(np.flatnonzero(model.classes_ == true_label)[0])
    return float(probabilities[class_index])


def off_intervals(p_values, threshold=OFF_P_THRESHOLD, minimum=MIN_OFF_POINTS):
    off = np.zeros(len(p_values), dtype=bool)
    for a, b in runs(p_values > threshold):
        if b - a >= minimum:
            off[a:b] = True
    return off


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("matfile", nargs="?", default="210921.mat")
    parser.add_argument("--shuffles", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)

    data = sio.loadmat(args.matfile)
    spikes = data["spks"].astype(np.float32)
    cue_all = data["cueAngIdx"].ravel().astype(int)
    correct_all = data["isCorr"].ravel().astype(bool)
    tc = data["tc"].ravel()

    # Paper: 100 ms boxcar; sample rates every 10 ms.
    rates = uniform_filter1d(spikes, size=100, axis=1, mode="nearest") * 1000.0
    rates = rates[:, ::10, :]
    times = tc[::10]

    # State labels cover cue and delay epochs; use actual dataset time values.
    epoch = (times >= -500) & (times <= 1400)
    rates, times = rates[:, epoch, :], times[epoch]

    output_dir = Path(Path(args.matfile).stem + "_paper_states")
    output_dir.mkdir(exist_ok=True)

    summary_rows = []
    for cue_a, cue_b in PAIRS:
        selected = correct_all & np.isin(cue_all, [cue_a, cue_b])
        pair_rates = rates[selected]
        cue = cue_all[selected]
        y = (cue == cue_b).astype(int)
        n_trials, n_times, n_units = pair_rates.shape

        print(f"\nCue pair {cue_a} vs {cue_b}: {n_trials} correct trials "
              f"({np.sum(y == 0)} vs {np.sum(y == 1)}), {n_units} units, "
              f"{n_times} time points")
        if min(np.sum(y == 0), np.sum(y == 1)) < 2:
            print("Skipping pair: insufficient trials in one class.")
            continue

        # Paper states firing rates were z-scored across trials for each unit/time.
        mean = pair_rates.mean(axis=0, keepdims=True)
        sd = pair_rates.std(axis=0, keepdims=True, ddof=0)
        sd[sd == 0] = 1.0
        X = (pair_rates - mean) / sd

        real = np.full((n_trials, n_times), np.nan, dtype=np.float32)
        null = np.full((n_trials, n_times, args.shuffles), np.nan, dtype=np.float32)

        # Leave-one-trial-out; each time point has its own logistic model.
        for ti in range(n_times):
            Xt = X[:, ti, :]
            for test_i in range(n_trials):
                train_mask = np.arange(n_trials) != test_i
                X_train_all, y_train_all = Xt[train_mask], y[train_mask]

                # Subsample to equalize class counts, as in the Methods.
                i0 = np.flatnonzero(y_train_all == 0)
                i1 = np.flatnonzero(y_train_all == 1)
                n_each = min(len(i0), len(i1))
                if n_each == 0:
                    continue
                chosen = np.r_[rng.choice(i0, n_each, replace=False),
                               rng.choice(i1, n_each, replace=False)]
                X_train = X_train_all[chosen]
                y_train = y_train_all[chosen]
                X_test = Xt[[test_i]]

                model = LogisticRegression(solver="liblinear", max_iter=2000,
                                           random_state=args.seed)
                model.fit(X_train, y_train)
                real[test_i, ti] = correct_class_probability(model, X_test, y[test_i])

                for s in range(args.shuffles):
                    y_perm = rng.permutation(y_train)
                    null_model = LogisticRegression(solver="liblinear", max_iter=2000,
                                                    random_state=args.seed + s + 1)
                    null_model.fit(X_train, y_perm)
                    null[test_i, ti, s] = correct_class_probability(
                        null_model, X_test, y[test_i]
                    )
            print(f"  processed time point {ti + 1}/{n_times}", end="\r", flush=True)
        print()

        on_mask = np.zeros((n_trials, n_times), dtype=bool)
        off_mask = np.zeros_like(on_mask)
        z_scores = np.full_like(real, np.nan)
        p_point = np.full_like(real, np.nan)
        cluster_rows = []

        for tr in range(n_trials):
            if not np.isfinite(real[tr]).all() or not np.isfinite(null[tr]).all():
                continue

            z, accepted, _ = author_cluster_mass(real[tr], null[tr].T)
            z_scores[tr] = z
            for start, end, mass, p in accepted:
                on_mask[tr, start:end] = True
                cluster_rows.append((tr, start, end, mass, p))

            # Reconstructed empirical right-tail p-value for Off-state detection.
            # The authors' complete pointwise p-value code was not in the public repo.
            p_point[tr] = (
                1 + np.sum(null[tr] >= real[tr, :, None], axis=1)
            ) / (args.shuffles + 1)
            off_mask[tr] = off_intervals(p_point[tr])

        on_runs = [(tr, end - start) for tr, start, end, _, _ in cluster_rows]
        off_runs_all = [(tr, end - start) for tr in range(n_trials)
                        for start, end in runs(off_mask[tr])]
        on_counts = np.array([sum(1 for tr0, _ in on_runs if tr0 == tr)
                              for tr in range(n_trials)])
        off_counts = np.array([sum(1 for tr0, _ in off_runs_all if tr0 == tr)
                               for tr in range(n_trials)])

        np.savez_compressed(
            output_dir / f"pair_{cue_a}_{cue_b}.npz",
            times=times, cue=cue, real_confidence=real, null_confidence=null,
            z_score=z_scores, pointwise_p=p_point,
            on_state=on_mask, off_state=off_mask,
            on_clusters=np.asarray(cluster_rows, dtype=float).reshape(-1, 5),
        )

        mean_on_dur = 10 * np.mean([d for _, d in on_runs]) if on_runs else 0.0
        mean_off_dur = 10 * np.mean([d for _, d in off_runs_all]) if off_runs_all else 0.0
        print(f"  accepted On clusters: {len(cluster_rows)}")
        print(f"  mean On clusters/trial: {on_counts.mean():.3f}")
        print(f"  mean On duration: {mean_on_dur:.1f} ms")
        print(f"  mean Off clusters/trial: {off_counts.mean():.3f}")
        print(f"  mean Off duration: {mean_off_dur:.1f} ms")

        # Plot one illustrative trial; all trials are saved in the NPZ.
        ex = int(np.argmax(on_counts + off_counts))
        fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
        axes[0].plot(times, real[ex], label="True-label confidence")
        axes[0].plot(times, null[ex].mean(axis=1), label="Mean shuffled confidence")
        axes[0].set_ylabel("Confidence")
        axes[0].legend()
        axes[1].plot(times, z_scores[ex])
        axes[1].axhline(Z_THRESHOLD, ls="--", color="black")
        axes[1].axhline(-Z_THRESHOLD, ls=":", color="black")
        axes[1].set_ylabel("z-score")
        axes[2].plot(times, p_point[ex])
        axes[2].axhline(OFF_P_THRESHOLD, ls="--", color="black")
        for a, b in runs(on_mask[ex]):
            axes[2].axvspan(times[a], times[min(b - 1, len(times) - 1)],
                            color="green", alpha=0.25)
        for a, b in runs(off_mask[ex]):
            axes[2].axvspan(times[a], times[min(b - 1, len(times) - 1)],
                            color="grey", alpha=0.20)
        axes[2].set_ylabel("Pointwise p")
        axes[2].set_xlabel("Time from cue onset (ms)")
        fig.suptitle(f"{Path(args.matfile).name}: cue {cue_a} vs {cue_b}, trial {ex}")
        fig.tight_layout()
        fig.savefig(output_dir / f"pair_{cue_a}_{cue_b}_example.png", dpi=150)
        plt.close(fig)

        summary_rows.append(
            (cue_a, cue_b, n_trials, len(cluster_rows),
             float(on_counts.mean()), float(off_counts.mean()),
             mean_on_dur, mean_off_dur)
        )

    with open(output_dir / "summary.txt", "w") as f:
        f.write("Reconstructed On/Off state analysis\n")
        f.write("The public repo supplied clusterMassOneSampZ.m, not the complete calling pipeline.\n")
        f.write("Classifier/null generation and Off p-values are reconstructions, not bit-for-bit exact.\n\n")
        for row in summary_rows:
            f.write(
                f"pair {row[0]} vs {row[1]}: n_trials={row[2]}, "
                f"On clusters={row[3]}, mean On/trial={row[4]:.3f}, "
                f"mean Off/trial={row[5]:.3f}, mean On duration={row[6]:.1f} ms, "
                f"mean Off duration={row[7]:.1f} ms\n"
            )
    print(f"\nSaved results to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
