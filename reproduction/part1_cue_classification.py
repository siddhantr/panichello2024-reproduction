#!/usr/bin/env python3
"""
Part 1 — Cue classification and confidence generation
Reproduction attempt of Panichello et al. (2024) Nature 636:422-429,
"Intermittent rate coding and cue-specific ensembles support working memory".

Scope: leave-one-trial-out, time-resolved binary logistic classification of the
test trial's cue location vs. the opposite location, the classifier
confidence (posterior probability of the CORRECT label), time-resolved accuracy,
and shuffled-label control classifiers (published default: 50 repetitions).

NOT implemented here (later parts): z-scoring of confidence against the null,
cluster-mass correction, On/Off labelling, tuning, CCG / connectivity analyses.

Every methodological choice is tagged in comments as one of
  [PAPER]      explicitly reported in the paper's Methods/main text
  [FITCLINEAR] default behaviour of MATLAB fitclinear (MathWorks docs), which the
               paper names as the implementation; whether the authors overrode
               any default is NOT reported
  [ASSUMPTION] not specified in the paper or the public code; our choice

Usage:
  python3 part1_cue_classification.py [SESSION.mat] [--n-shuffles 50] [--n-jobs 4]
"""

import os

# Keep BLAS single-threaded per process; we parallelise across test trials.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
DEFAULT_DIR = Path("~/Downloads/dyrad").expanduser()
DEFAULT_SESSION = DEFAULT_DIR / "210921.mat"

PUBLISHED_N_SHUFFLES = 50      # [PAPER] "repeated ... 50 times, randomly shuffling the labels"
BOXCAR_MS = 100.0              # [PAPER] delta functions convolved with a 100 ms boxcar
STEP_MS = 10.0                 # [PAPER] sampling interval 10 ms
DELAY_WINDOW_MS = (500.0, 1400.0)  # [PAPER] memory-delay analyses confined to 500-1400 ms
DEFAULT_TMAX_MS = 1400.0       # [ASSUMPTION] classify up to end of the shortest delay
GRAD_TOL = 1e-6                # [FITCLINEAR] GradientTolerance default (BFGS/LBFGS)
MAX_ITER = 1000                # [FITCLINEAR] IterationLimit default (BFGS/LBFGS)
SGD_BATCH = 10                 # [FITCLINEAR] BatchSize default (dense X)
SGD_PASSES = 1                 # [FITCLINEAR] PassLimit default
P_SGD_THRESHOLD = 100          # [FITCLINEAR] ridge + >100 predictors -> default solver 'sgd'


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def die(msg):
    print(f"\nERROR: {msg}\n", file=sys.stderr, flush=True)
    sys.exit(1)


# ----------------------------------------------------------------------------
# A. Loading and inspection
# ----------------------------------------------------------------------------
def print_readme(session_path):
    readme = session_path.parent / "README.md"
    if not readme.exists():
        log(f"No README.md found next to the session ({readme}).")
        return
    log(f"Contents of {readme} (first 80 lines) — check these against the "
        "variable checks below:")
    print("-" * 78)
    with open(readme, "r", errors="replace") as fh:
        for k, line in enumerate(fh):
            if k >= 80:
                print("... [truncated]")
                break
            print("  " + line.rstrip())
    print("-" * 78, flush=True)


def load_mat(path):
    """Load a MATLAB file (v5/v7 via scipy, v7.3/HDF5 via h5py)."""
    try:
        import h5py
        is_h5 = h5py.is_hdf5(str(path))
    except ImportError:
        h5py, is_h5 = None, False

    if is_h5:
        out = {}
        with h5py.File(str(path), "r") as f:
            for k in f.keys():
                if k.startswith("#"):
                    continue
                obj = f[k]
                if isinstance(obj, h5py.Dataset):
                    arr = obj[()]
                    # MATLAB writes column-major; h5py exposes reversed dims.
                    out[k] = np.transpose(arr) if arr.ndim > 1 else arr
                else:
                    out[k] = f"<HDF5 group with keys {list(obj.keys())}>"
        return out, "HDF5 (MATLAB v7.3)"

    try:
        from scipy.io import loadmat
    except ImportError:
        die("scipy is required: pip install scipy")
    try:
        d = loadmat(str(path), squeeze_me=False, struct_as_record=False)
    except NotImplementedError:
        die("This looks like a MATLAB v7.3 file; install h5py: pip install h5py")
    return {k: v for k, v in d.items() if not k.startswith("__")}, "MATLAB v5/v7"


def describe_vars(d):
    log("Variables in file:")
    for k, v in d.items():
        if isinstance(v, np.ndarray):
            print(f"    {k:<16s} ndarray  shape={v.shape}  dtype={v.dtype}")
        else:
            print(f"    {k:<16s} {type(v).__name__}  {str(v)[:60]}")
    sys.stdout.flush()


def as_vector(d, name, required=True):
    if name not in d:
        if required:
            die(f"Variable '{name}' not found. Available: {list(d.keys())}")
        return None
    v = d[name]
    if hasattr(v, "toarray"):  # scipy sparse
        v = v.toarray()
    v = np.asarray(v)
    if v.dtype == object:
        die(f"'{name}' is a MATLAB cell/struct (dtype=object); this script "
            "expects a numeric vector. Inspect the README and adapt as_vector().")
    v = np.squeeze(v)
    if v.ndim != 1:
        die(f"'{name}' should be a vector, got shape {v.shape}")
    return v.astype(float)


def orient_spikes(spks, n_trials, n_time):
    """Return a view of spks with axes (trial, time, neuron)."""
    if hasattr(spks, "toarray"):
        die("'spks' is a sparse matrix; a 3-D trial x time x neuron array was "
            "expected. Check the README and adapt orient_spikes().")
    spks = np.asarray(spks)
    if spks.dtype == object:
        die("'spks' is a cell array (dtype=object); expected a 3-D numeric array.")
    if spks.ndim != 3:
        die(f"'spks' must be 3-D, got shape {spks.shape}")
    shp = spks.shape
    if shp[0] == n_trials and shp[1] == n_time:
        return spks, (0, 1, 2)
    import itertools
    matches = [p for p in itertools.permutations(range(3))
               if shp[p[0]] == n_trials and shp[p[1]] == n_time]
    if len(matches) != 1:
        die(f"Cannot identify spks axes: shape {shp}, n_trials={n_trials} "
            f"(from cueAngIdx), n_time={n_time} (from tc).")
    log(f"WARNING: spks axes are not trial x time x neuron; using permutation "
        f"{matches[0]} (no data copied).")
    return np.transpose(spks, matches[0]), matches[0]


def time_in_ms(tc):
    dt = float(np.median(np.diff(tc)))
    if dt <= 0:
        die("tc is not strictly increasing.")
    unit = "ms"
    if dt < 0.01:  # ~0.001 -> seconds
        tc = tc * 1000.0
        unit = "s (converted to ms)"
        dt = float(np.median(np.diff(tc)))
    if abs(dt - 1.0) > 0.05:
        die(f"Expected 1 ms bins; median tc spacing = {dt:.4f} ms.")
    if np.max(np.abs(np.diff(tc) - dt)) > 0.05:
        die("tc spacing is not uniform.")
    return tc, dt, unit


def build_opposite_map(cue_idx, cue_ang, included):
    """Map each cue label to the label located 180 deg away, using cueAng."""
    labels = np.unique(cue_idx[included])
    info = {"labels": labels.tolist(), "method": None, "angles_deg": {}}
    if cue_ang is None or not np.all(np.isfinite(cue_ang[included])):
        if len(labels) != 8:
            die("cueAng unusable and there are not 8 cue labels; cannot pair "
                "opposite locations.")
        log("WARNING: cueAng missing/invalid -> falling back to opposite = "
            "label index + 4 (mod 8). This is an ASSUMPTION about numbering.")
        srt = np.sort(labels)
        opp = {float(srt[i]): float(srt[(i + 4) % 8]) for i in range(8)}
        info["method"] = "index+4 (fallback, ASSUMPTION)"
        return opp, info

    a = cue_ang[included]
    is_rad = np.nanmax(np.abs(a)) <= 2 * np.pi + 1e-6
    a_deg = np.degrees(a) if is_rad else a.copy()
    info["cueAng_units_detected"] = "radians" if is_rad else "degrees"
    mean_ang = {}
    for lab in labels:
        th = np.radians(a_deg[cue_idx[included] == lab])
        m = np.degrees(np.arctan2(np.mean(np.sin(th)), np.mean(np.cos(th)))) % 360
        spread = np.degrees(np.max(np.abs(np.angle(np.exp(1j * (th - np.radians(m)))))))
        if spread > 1.0:
            die(f"cueAng varies by {spread:.2f} deg within cueAngIdx={lab}; "
                "labels and angles are inconsistent.")
        mean_ang[float(lab)] = float(m)
    info["angles_deg"] = {str(k): round(v, 3) for k, v in mean_ang.items()}

    opp = {}
    for lab, m in mean_ang.items():
        target = (m + 180.0) % 360
        best = min(mean_ang, key=lambda l: abs(((mean_ang[l] - target) + 180) % 360 - 180))
        err = abs(((mean_ang[best] - target) + 180) % 360 - 180)
        if err > 5.0:
            die(f"No cue location ~180 deg from label {lab} ({m:.1f} deg).")
        opp[lab] = best
    for lab, o in opp.items():
        if opp[o] != lab:
            die("Opposite-location map is not symmetric; check cueAng.")
    info["method"] = "cueAng + 180 deg"
    return opp, info


# ----------------------------------------------------------------------------
# B. Firing rates
# ----------------------------------------------------------------------------
def smoothed_rates(spks, tc_ms, dt_ms, tmin, tmax, trial_sel):
    """
    [PAPER] Each spike is a delta function convolved with a 100 ms boxcar, sampled
    every 10 ms. [ASSUMPTION] centred (acausal) window [t-50, t+50) ms; the paper
    does not say whether the boxcar is centred or causal. Only sample times whose
    full window lies inside the recorded epoch are kept (no edge padding).
    Output in spikes/s (scale is irrelevant after z-scoring).
    """
    half = int(round((BOXCAR_MS / 2) / dt_ms))
    n_time = len(tc_ms)
    grid = np.arange(np.ceil(tmin / STEP_MS) * STEP_MS, tmax + 1e-9, STEP_MS)
    idx = np.clip(np.searchsorted(tc_ms, grid), 0, n_time - 1)
    # pick nearest bin
    left = np.clip(idx - 1, 0, n_time - 1)
    idx = np.where(np.abs(tc_ms[left] - grid) <= np.abs(tc_ms[idx] - grid), left, idx)
    ok = (idx - half >= 0) & (idx + half <= n_time) & (np.abs(tc_ms[idx] - grid) <= dt_ms / 2 + 1e-9)
    grid, idx = grid[ok], idx[ok]
    if len(grid) == 0:
        die("No valid sample times in the requested window.")
    n_tr, n_u = len(trial_sel), spks.shape[2]
    rates = np.empty((n_tr, len(grid), n_u), dtype=np.float64)
    is_float = np.issubdtype(spks.dtype, np.floating)
    acc = np.float64 if is_float else np.int64
    for k, i in enumerate(idx):
        block = spks[trial_sel, i - half:i + half, :]
        rates[:, k, :] = block.sum(axis=1, dtype=acc) * (1000.0 / BOXCAR_MS)
    return rates, grid, tc_ms[idx]


def zscore_across_trials(rates):
    """[PAPER] z-scored across trials for each unit and time point, before
    classification (i.e. before leave-one-out; the test trial is included).
    [ASSUMPTION] MATLAB zscore convention (ddof=1); zero-variance -> 0."""
    mu = rates.mean(axis=0, keepdims=True)
    sd = rates.std(axis=0, ddof=1, keepdims=True)
    z = np.divide(rates - mu, sd, out=np.zeros_like(rates), where=sd > 0)
    return z.astype(np.float32), int(np.sum(sd == 0))


# ----------------------------------------------------------------------------
# C/D. Classifier (worker side)
# ----------------------------------------------------------------------------
_G = {}


def resolve_solver(mode, n_predictors):
    """'fitclinear' = what fitclinear(...,'Learner','logistic') does with default
    options: BFGS (to convergence) if <=100 predictors, else SGD."""
    if mode == "fitclinear":
        return "sgd" if n_predictors > P_SGD_THRESHOLD else "lbfgs"
    return mode


def _init_worker(Z, labels, opp_items, n_shuffles, seed, lam_mode, solver):
    from scipy.optimize import minimize
    from scipy.special import expit
    _G.update(Z=Z, labels=labels, opp=dict(opp_items), R=n_shuffles, seed=seed,
              lam_mode=lam_mode, minimize=minimize, expit=expit,
              solver=resolve_solver(solver, Z.shape[2]))


def _sgd_all_timepoints(Xtr, y, lam, rng):
    """
    Emulation of fitclinear's default SGD (ridge, logistic), run for all time
    points at once (each time point is still its own independent classifier).
    From the MathWorks documentation [FITCLINEAR]:
      objective  (1/n) sum log(1+exp(-s f)) + (lam/2)||w||^2, bias unpenalised
      Beta init 0; Bias init = mean(g), g = +1 positive class / -1 otherwise
      BatchSize 10, PassLimit 1
      LearnRate gamma0 = 1/sqrt(1 + max_i ||x_i||^2)
      gamma_t = gamma0 / (1 + lam*gamma0*t)   (c = 1 for 'sgd')
    [ASSUMPTION] (undocumented internals): observations visited in random
    order; t counts mini-batches; the OptimizeLearnRate halving and the
    BetaTolerance early stop are not emulated (with gamma0 ~ 1/sqrt(p) the
    objective does not diverge, and a single pass is short).
    Xtr: (T, n, P); y in {0,1}. Returns w (T,P), b (T,).
    """
    expit = _G["expit"]
    T, n, P = Xtr.shape
    s = 2.0 * y - 1.0
    gamma0 = 1.0 / np.sqrt(1.0 + np.max(np.einsum("tnp,tnp->tn", Xtr, Xtr), axis=1))
    w = np.zeros((T, P))
    b = np.full(T, s.mean())
    order = rng.permutation(n)
    it = 0
    for _ in range(SGD_PASSES):
        for k in range(0, n, SGD_BATCH):
            idx = order[k:k + SGD_BATCH]
            Xb, sb = Xtr[:, idx, :], s[idx]
            m = np.einsum("tbp,tp->tb", Xb, w) + b[:, None]
            g = -sb[None, :] * expit(-sb[None, :] * m)            # dLoss/dm
            gw = np.einsum("tb,tbp->tp", g, Xb) / len(idx) + lam * w
            gb = g.mean(axis=1)
            gamma = gamma0 / (1.0 + lam * gamma0 * it)
            w -= gamma[:, None] * gw
            b -= gamma * gb
            it += 1
    return w, b


def _fit_logistic(X, y, lam, w0):
    """
    [FITCLINEAR] Learner='logistic', Regularization='ridge', Lambda='auto'=1/n,
    bias unpenalised. Objective:
        J(w,b) = (1/n) sum_i log(1 + exp(-s_i (x_i.w + b))) + (lam/2)||w||^2,
        s_i = 2*y_i - 1.
    Solved to convergence with L-BFGS (gtol 1e-6). NOTE: with >100 predictors
    fitclinear's DEFAULT solver is SGD (1 pass, batch 10), which only
    approximates this minimiser; whether the authors kept that default is not
    reported. See the summary file.
    """
    minimize, expit = _G["minimize"], _G["expit"]
    n, p = X.shape
    s = 2.0 * y - 1.0

    def f(wb):
        w, b = wb[:p], wb[p]
        z = -s * (X @ w + b)
        loss = np.logaddexp(0.0, z).mean() + 0.5 * lam * (w @ w)
        g_m = -s * expit(z) / n
        return loss, np.concatenate([X.T @ g_m + lam * w, [g_m.sum()]])

    res = minimize(f, w0, jac=True, method="L-BFGS-B",
                   options={"maxiter": MAX_ITER, "gtol": GRAD_TOL})
    return res.x, bool(res.success)


def _run_trial(i):
    """Leave-one-out for test trial i (index into included trials).
    Returns per-time-point P(class A), confidence, and the shuffle versions."""
    Z, labels, opp, R = _G["Z"], _G["labels"], _G["opp"], _G["R"]
    n_trials, T, P = Z.shape
    c = labels[i]
    o = opp[c]
    cls_A = min(c, o)  # canonical coding of the pair: class A = smaller label
    same = np.flatnonzero((labels == c) & (np.arange(n_trials) != i))
    oppo = np.flatnonzero(labels == o)
    n_min = min(len(same), len(oppo))
    out_nan = dict(i=i, pA=np.full(T, np.nan), conf=np.full(T, np.nan),
                   pA_sh=np.full((R, T), np.nan), conf_sh=np.full((R, T), np.nan),
                   n_per_class=n_min, n_nonconv=0)
    if n_min < 2:
        return out_nan

    n_nonconv = 0

    def one_run(rep, shuffle):
        nonlocal n_nonconv
        # [ASSUMPTION] RNG stream fixed per (seed, trial, repetition) so results
        # do not depend on worker scheduling.
        rng = np.random.default_rng([_G["seed"], i, rep])
        # [PAPER] subsample during training to equalise the two classes.
        # [ASSUMPTION] one subsample per test trial (and per shuffle repetition),
        # shared across all time points.
        tr_same = rng.choice(same, n_min, replace=False) if len(same) > n_min else same
        tr_oppo = rng.choice(oppo, n_min, replace=False) if len(oppo) > n_min else oppo
        tr = np.concatenate([tr_same, tr_oppo])
        y = (labels[tr] == cls_A).astype(float)
        if shuffle:
            # [PAPER] shuffle the labels of the training set for each test trial.
            # [ASSUMPTION] permutation applied after balancing, fixed across time.
            y = rng.permutation(y)
        n = len(tr)
        lam = 1.0 / n if _G["lam_mode"] == "auto" else float(_G["lam_mode"])
        if _G["solver"] == "sgd":
            Xtr = np.transpose(Z[tr], (1, 0, 2)).astype(np.float64)   # (T, n, P)
            w, b = _sgd_all_timepoints(Xtr, y, lam, rng)
            m = np.einsum("tp,tp->t", Z[i].astype(np.float64), w) + b
            pA = 1.0 / (1.0 + np.exp(-m))
            conf = pA if c == cls_A else 1.0 - pA
            return pA, conf
        pA = np.empty(T)
        wb = np.zeros(P + 1)  # [FITCLINEAR] Beta init zeros; bias init = mean(g) = 0 when balanced
        for t in range(T):    # [PAPER] a unique classifier per time point
            X = Z[tr, t, :].astype(np.float64)
            wb, ok = _fit_logistic(X, y, lam, wb)  # warm start from previous t
            n_nonconv += (not ok)
            m = float(Z[i, t, :].astype(np.float64) @ wb[:P] + wb[P])
            pA[t] = 1.0 / (1.0 + np.exp(-m))
        # [PAPER] confidence = probability assigned to the CORRECT label at test
        conf = pA if c == cls_A else 1.0 - pA
        return pA, conf

    pA, conf = one_run(0, shuffle=False)
    pA_sh = np.empty((R, T))
    conf_sh = np.empty((R, T))
    for r in range(R):
        pA_sh[r], conf_sh[r] = one_run(r + 1, shuffle=True)
    return dict(i=i, pA=pA, conf=conf, pA_sh=pA_sh, conf_sh=conf_sh,
                n_per_class=n_min, n_nonconv=n_nonconv)


# ----------------------------------------------------------------------------
# E. Outputs
# ----------------------------------------------------------------------------
def make_figure(path, t, conf, conf_sh, acc, acc_sh, labels, pref, delay_mask):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    R = conf_sh.shape[1]
    fig, ax = plt.subplots(2, 2, figsize=(12, 8.5))

    a = ax[0, 0]
    a.plot(t, np.nanmean(conf, 0), "k", lw=2, label="real labels: mean confidence")
    if R > 0:
        m_sh = np.nanmean(conf_sh, axis=0)  # (R, T): trial-mean per shuffle
        a.plot(t, np.nanmean(m_sh, 0), color="tab:blue", lw=1.5,
               label=f"shuffled labels: mean of {R} reps")
        a.fill_between(t, np.nanpercentile(m_sh, 2.5, 0), np.nanpercentile(m_sh, 97.5, 0),
                       color="tab:blue", alpha=0.25, label="shuffled: 2.5-97.5% of reps")
    a.axhline(0.5, ls="--", c="grey")
    a.axvspan(*DELAY_WINDOW_MS, color="0.9", zorder=0)
    a.set(xlabel="time from cue onset (ms)", ylabel="P(correct label)",
          title="Raw classifier confidence (trial mean)")
    a.legend(fontsize=8)

    a = ax[0, 1]
    a.plot(t, acc, "k", lw=2, label="real labels")
    if R > 0:
        a.plot(t, acc_sh.mean(0), color="tab:blue", label="shuffled: mean")
        a.fill_between(t, np.percentile(acc_sh, 2.5, 0), np.percentile(acc_sh, 97.5, 0),
                       color="tab:blue", alpha=0.25, label="shuffled: 2.5-97.5%")
    a.axhline(0.5, ls="--", c="grey")
    a.axvspan(*DELAY_WINDOW_MS, color="0.9", zorder=0)
    a.set(xlabel="time from cue onset (ms)", ylabel="proportion correct",
          title="Classification accuracy (cf. Fig. 2c)", ylim=(0.3, 1.02))
    a.legend(fontsize=8)

    a = ax[1, 0]
    sel = np.flatnonzero(labels == pref)
    im = a.imshow(conf[sel], aspect="auto", origin="upper", cmap="coolwarm",
                  vmin=0.5, vmax=1.0, extent=[t[0], t[-1], len(sel), 0],
                  interpolation="nearest")
    fig.colorbar(im, ax=a, label="confidence (clipped 0.5-1)")
    a.set(xlabel="time from cue onset (ms)", ylabel="trial (ordinal)",
          title=f"Single-trial confidence, preferred cue {pref:g} (cf. Fig. 3a / ED Fig. 3)")

    a = ax[1, 1]
    ex = sel[np.linspace(0, len(sel) - 1, min(3, len(sel))).astype(int)]
    for k, j in enumerate(ex):
        off = k * 1.1
        a.plot(t, conf[j] + off, "k", lw=1)
        if R > 0:
            a.fill_between(t, np.percentile(conf_sh[j], 2.5, 0) + off,
                           np.percentile(conf_sh[j], 97.5, 0) + off,
                           color="tab:blue", alpha=0.3)
        a.axhline(0.5 + off, ls="--", c="grey", lw=0.7)
    a.set(xlabel="time from cue onset (ms)", ylabel="confidence (offset per trial)",
          title="Example trials: real (black) vs that trial's shuffle range (blue)\n"
                "(raw values only — NOT On/Off labels)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_csv(path, header, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", nargs="?", default=str(DEFAULT_SESSION),
                    help=f"path to a session .mat file (default {DEFAULT_SESSION})")
    ap.add_argument("--n-shuffles", type=int, default=PUBLISHED_N_SHUFFLES,
                    help="shuffled-label repetitions (published: 50; use 0 for a "
                         "fast real-label-only check)")
    ap.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                    help="parallel worker processes")
    ap.add_argument("--tmin", type=float, default=None,
                    help="first sample time, ms from cue (default: earliest valid)")
    ap.add_argument("--tmax", type=float, default=DEFAULT_TMAX_MS,
                    help="last sample time, ms from cue (default 1400)")
    ap.add_argument("--min-spikes", type=int, default=0,
                    help="exclude units with fewer spikes than this WITHIN THE FILE "
                         "(paper's rule is 1000 spikes over the whole ~3 h session; "
                         "default 0 = no extra exclusion)")
    ap.add_argument("--lambda", dest="lam", default="auto",
                    help="ridge strength; 'auto' = 1/n_train (fitclinear default)")
    ap.add_argument("--solver", choices=["fitclinear", "lbfgs", "sgd"], default="fitclinear",
                    help="'fitclinear' (default) = MATLAB fitclinear default behaviour: "
                         "single-pass SGD if >100 units, else BFGS to convergence. "
                         "'lbfgs' = always solve the ridge objective to convergence. "
                         "'sgd' = always use the SGD emulation.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-test-trials", type=int, default=None,
                    help="debug only: classify just the first N included trials")
    return ap.parse_args()


def main():
    args = parse_args()
    t_start = time.time()
    session = Path(args.session).expanduser().resolve()
    if not session.exists():
        die(f"Session file not found: {session}\nAvailable .mat files in "
            f"{DEFAULT_DIR}: {sorted(p.name for p in DEFAULT_DIR.glob('*.mat'))}")
    if args.n_shuffles < 0:
        die("--n-shuffles must be >= 0")
    if args.lam != "auto":
        try:
            if float(args.lam) < 0:
                raise ValueError
        except ValueError:
            die("--lambda must be 'auto' or a non-negative number")

    log(f"Session: {session.name}")
    print_readme(session)

    # ---- A. load & inspect ----------------------------------------------
    d, fmt = load_mat(session)
    log(f"File format: {fmt}")
    describe_vars(d)
    for need in ("spks", "tc", "cueAngIdx"):
        if need not in d:
            die(f"Required variable '{need}' missing.")

    cue_idx = as_vector(d, "cueAngIdx")
    tc_raw = as_vector(d, "tc")
    is_corr = as_vector(d, "isCorr", required=False)
    cue_ang = as_vector(d, "cueAng", required=False)
    n_trials_all = len(cue_idx)
    tc_ms, dt_ms, tc_unit = time_in_ms(tc_raw)
    spks, perm = orient_spikes(d["spks"], n_trials_all, len(tc_ms))
    n_units_all = spks.shape[2]

    if is_corr is None:
        log("WARNING: 'isCorr' not found -> treating all trials as correct.")
        is_corr = np.ones(n_trials_all)
    if len(is_corr) != n_trials_all:
        die(f"isCorr length {len(is_corr)} != number of trials {n_trials_all}")
    if cue_ang is not None and len(cue_ang) != n_trials_all:
        die(f"cueAng length {len(cue_ang)} != number of trials {n_trials_all}")

    # spike-value sanity (sampled to keep memory low)
    probe = np.asarray(spks[: min(5, n_trials_all)])
    if np.issubdtype(probe.dtype, np.floating):
        n_nan = int(np.isnan(probe).sum())
        if n_nan:
            log(f"NOTE: NaNs present in spks (first trials: {n_nan}); trials with "
                "NaN inside the analysis window will be excluded.")
        finite = probe[np.isfinite(probe)]
    else:
        finite = probe.ravel()
    if finite.size and (finite.min() < 0 or np.any(finite != np.round(finite))):
        die("spks contains negative or non-integer values; expected spike counts.")

    print()
    log("SESSION SUMMARY")
    print(f"    file             : {session.name}")
    print(f"    trials           : {n_trials_all}")
    print(f"    neurons (units)  : {n_units_all}")
    print(f"    tc units         : {tc_unit}; bin = {dt_ms:.3f} ms")
    print(f"    time range       : {tc_ms[0]:.1f} to {tc_ms[-1]:.1f} ms re cue onset")
    print(f"    max spikes/bin   : {finite.max() if finite.size else 'n/a'} (first trials)")
    corr_mask = is_corr == 1
    valid_cue = np.isfinite(cue_idx)
    print(f"    correct trials   : {int(corr_mask.sum())}")
    print(f"    incorrect/other  : {int((~corr_mask).sum())}  "
          f"(unique isCorr values: {np.unique(is_corr[np.isfinite(is_corr)]).tolist()})")
    print("    cue counts (all / correct):")
    for lab in np.unique(cue_idx[valid_cue]):
        print(f"        cueAngIdx={lab:g}: {int((cue_idx == lab).sum()):4d} / "
              f"{int(((cue_idx == lab) & corr_mask).sum()):4d}")
    sys.stdout.flush()

    # ---- trial inclusion --------------------------------------------------
    reason = np.array([""] * n_trials_all, dtype=object)
    reason[~corr_mask] = "incorrect"         # [PAPER] incorrect trials excluded
    reason[~valid_cue & (reason == "")] = "invalid cue label"
    included = reason == ""

    opp, cue_info = build_opposite_map(cue_idx, cue_ang, included)
    log(f"Opposite-location map ({cue_info['method']}): "
        + ", ".join(f"{k:g}->{v:g}" for k, v in sorted(opp.items())))
    if cue_info.get("angles_deg"):
        log(f"Cue angles (deg) per label: {cue_info['angles_deg']}")

    # ---- unit inclusion ---------------------------------------------------
    unit_spikes = np.zeros(n_units_all)
    for j in range(0, n_trials_all, 25):
        blk = np.asarray(spks[j:j + 25])
        unit_spikes += np.nansum(blk, axis=(0, 1))
    n_low = int((unit_spikes < 1000).sum())
    log(f"Units with <1000 spikes within this file's trial epochs: {n_low}/{n_units_all} "
        "(paper's 1000-spike rule used the whole ~3 h recording, which is not in "
        "the file; this count is only a lower-bound diagnostic).")
    unit_keep = unit_spikes >= args.min_spikes
    if args.min_spikes > 0:
        log(f"--min-spikes {args.min_spikes}: keeping {int(unit_keep.sum())} units.")
    if unit_keep.sum() < 2:
        die("Fewer than 2 units remain.")

    # ---- B. firing rates --------------------------------------------------
    tmin = args.tmin if args.tmin is not None else tc_ms[0] + BOXCAR_MS / 2
    tmax = min(args.tmax, tc_ms[-1] - BOXCAR_MS / 2 + dt_ms)
    sel_trials = np.flatnonzero(included)
    log(f"Computing 100 ms boxcar rates every 10 ms from {tmin:.0f} to {tmax:.0f} ms "
        f"for {len(sel_trials)} trials x {int(unit_keep.sum())} units ...")
    spks_u = spks if unit_keep.all() else spks[:, :, unit_keep]
    rates, grid, t_actual = smoothed_rates(spks_u, tc_ms, dt_ms, tmin, tmax, sel_trials)
    del d, spks, spks_u
    bad = ~np.all(np.isfinite(rates), axis=(1, 2))
    if bad.any():
        reason[sel_trials[bad]] = "NaN in analysis window"
        rates = rates[~bad]
        sel_trials = sel_trials[~bad]
        included = reason == ""
    log(f"Sample times: {len(grid)} points ({grid[0]:.0f} ... {grid[-1]:.0f} ms); "
        f"max |grid - bin centre| = {np.max(np.abs(grid - t_actual)):.2f} ms")

    labels = cue_idx[sel_trials]
    for lab in np.unique(labels):
        if opp[lab] not in set(labels):
            die(f"Cue {lab:g} has no trials at its opposite location {opp[lab]:g}.")

    Z, n_zero_var = zscore_across_trials(rates)
    del rates
    log(f"z-scored across trials (unit x time cells with zero variance set to 0: {n_zero_var})")

    # ---- C/D. classification -----------------------------------------------
    test_trials = np.arange(len(sel_trials))
    if args.max_test_trials:
        test_trials = test_trials[: args.max_test_trials]
        log(f"DEBUG: classifying only {len(test_trials)} test trials.")
    R = args.n_shuffles
    n_fits = len(test_trials) * len(grid) * (1 + R)
    log(f"Classification: {len(test_trials)} held-out trials x {len(grid)} time points "
        f"x (1 real + {R} shuffled) = {n_fits:,} logistic fits on {args.n_jobs} worker(s).")
    if R != PUBLISHED_N_SHUFFLES:
        log(f"NOTE: n_shuffles={R} differs from the published 50.")

    T = len(grid)
    nT = len(sel_trials)
    pA = np.full((nT, T), np.nan, np.float32)
    conf = np.full((nT, T), np.nan, np.float32)
    pA_sh = np.full((nT, R, T), np.nan, np.float32)
    conf_sh = np.full((nT, R, T), np.nan, np.float32)
    n_per_class = np.zeros(nT, int)
    n_nonconv = 0

    solver_used = resolve_solver(args.solver, Z.shape[2])
    log(f"Solver: --solver {args.solver} with {Z.shape[2]} units -> '{solver_used}'"
        + ("  (fitclinear default: >100 predictors)" if args.solver == "fitclinear" and solver_used == "sgd" else ""))
    init_args = (Z, labels, tuple(opp.items()), R, args.seed, args.lam, args.solver)

    def store(res):
        nonlocal n_nonconv
        i = res["i"]
        pA[i], conf[i] = res["pA"], res["conf"]
        pA_sh[i], conf_sh[i] = res["pA_sh"], res["conf_sh"]
        n_per_class[i] = res["n_per_class"]
        n_nonconv += res["n_nonconv"]

    t0 = time.time()
    every = max(1, len(test_trials) // 40)

    def progress(k):
        if k % every == 0 or k == len(test_trials):
            el = time.time() - t0
            eta = el / k * (len(test_trials) - k)
            log(f"  {k}/{len(test_trials)} test trials done | elapsed {el/60:.1f} min "
                f"| ETA {eta/60:.1f} min")

    if args.n_jobs <= 1:
        _init_worker(*init_args)
        for k, i in enumerate(test_trials, 1):
            store(_run_trial(int(i)))
            progress(k)
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=args.n_jobs, mp_context=ctx,
                                 initializer=_init_worker, initargs=init_args) as ex:
            futs = [ex.submit(_run_trial, int(i)) for i in test_trials]
            for k, f in enumerate(as_completed(futs), 1):
                store(f.result())
                progress(k)

    if n_nonconv:
        log(f"WARNING: {n_nonconv} of {n_fits:,} fits hit the iteration limit.")
    done = np.isin(np.arange(nT), test_trials) & np.isfinite(conf).all(1)
    if done.sum() == 0:
        die("No test trial could be classified (too few trials per class).")

    # ---- metrics --------------------------------------------------------------
    c_ok = conf[done]
    correct = c_ok > 0.5                                  # [PAPER] proportion correct
    acc = correct.mean(0)
    acc_sh = (conf_sh[done] > 0.5).mean(0) if R > 0 else np.zeros((0, T))  # (R, T)
    delay = (grid >= DELAY_WINDOW_MS[0]) & (grid <= DELAY_WINDOW_MS[1])
    acc_delay = float(acc[delay].mean()) if delay.any() else float("nan")
    lab_ok = labels[done]
    per_cue = {}
    for lab in np.unique(lab_ok):
        m = lab_ok == lab
        per_cue[lab] = (int(m.sum()), float(correct[m][:, delay].mean()) if delay.any() else np.nan,
                        float(c_ok[m][:, delay].mean()) if delay.any() else np.nan)
    pref = max(per_cue, key=lambda l: per_cue[l][2])  # greatest mean delay confidence

    diag_p = None
    if R > 0 and delay.any():
        null_delay = acc_sh[:, delay].mean(1)
        diag_p = float((1 + np.sum(null_delay >= acc_delay)) / (R + 1))

    # ---- E. save ----------------------------------------------------------------
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = session.parent / "part1_outputs" / f"{session.stem}_{solver_used}_shuf{R}_{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    log(f"Writing outputs to {out}")

    params = dict(
        session=session.name, n_shuffles=R, published_n_shuffles=PUBLISHED_N_SHUFFLES,
        boxcar_ms=BOXCAR_MS, step_ms=STEP_MS, boxcar_alignment="centred [t-50,t+50) (ASSUMPTION)",
        tmin_ms=float(grid[0]), tmax_ms=float(grid[-1]), delay_window_ms=DELAY_WINDOW_MS,
        lambda_=args.lam, solver_option=args.solver, solver_used=solver_used,
        seed=args.seed, min_spikes=args.min_spikes, spks_axis_permutation=perm,
        cue_pairing=cue_info, n_workers=args.n_jobs,
    )
    np.savez_compressed(
        out / "part1_results.npz",
        time_ms=grid, time_bin_centre_ms=t_actual,
        trial_number_1based=sel_trials + 1,          # rows of all per-trial arrays
        cue_idx=labels,
        cue_ang=(cue_ang[sel_trials] if cue_ang is not None else np.full(nT, np.nan)),
        opposite_idx=np.array([opp[l] for l in labels]),
        class_A_label=np.array([min(l, opp[l]) for l in labels]),
        classified=done, n_train_per_class=n_per_class,
        p_classA_real=pA, confidence_real=conf,
        p_classA_shuffled=pA_sh, confidence_shuffled=conf_sh,   # (trial, rep, time)
        accuracy_real=acc, accuracy_shuffled=acc_sh,            # acc over classified trials
        unit_indices_1based=np.flatnonzero(unit_keep) + 1,
        all_trials_included=included, all_trials_isCorr=is_corr,
        all_trials_cueAngIdx=cue_idx,
        params_json=json.dumps(params, default=str),
    )

    rows = []
    for k in range(T):
        r = [f"{grid[k]:.0f}", f"{acc[k]:.4f}", f"{np.mean(c_ok[:, k]):.4f}",
             int(done.sum())]
        if R > 0:
            m_sh = np.nanmean(conf_sh[done][:, :, k], 0)
            r += [f"{acc_sh[:, k].mean():.4f}", f"{np.percentile(acc_sh[:, k], 2.5):.4f}",
                  f"{np.percentile(acc_sh[:, k], 97.5):.4f}", f"{m_sh.mean():.4f}"]
        rows.append(r)
    hdr = ["time_ms", "accuracy_real", "mean_confidence_real", "n_test_trials"]
    if R > 0:
        hdr += ["accuracy_shuf_mean", "accuracy_shuf_p2.5", "accuracy_shuf_p97.5",
                "mean_confidence_shuf"]
    write_csv(out / "timecourse.csv", hdr, rows)

    trows = []
    row_of = {t: k for k, t in enumerate(sel_trials)}
    for j in range(n_trials_all):
        k = row_of.get(j)
        dc = (f"{np.mean(conf[k, delay]):.4f}" if k is not None and done[k] and delay.any() else "")
        ds = (f"{np.mean(conf_sh[k][:, delay]):.4f}" if k is not None and done[k] and R > 0 and delay.any() else "")
        trows.append([j + 1, f"{cue_idx[j]:g}", "" if cue_ang is None else f"{cue_ang[j]:g}",
                      f"{is_corr[j]:g}", int(k is not None and done[k]), reason[j] or
                      ("" if k is None or done[k] else "not classified"),
                      "" if not np.isfinite(cue_idx[j]) or cue_idx[j] not in opp else f"{opp[cue_idx[j]]:g}",
                      n_per_class[k] if k is not None else "", dc, ds])
    write_csv(out / "trials.csv",
              ["trial_1based", "cueAngIdx", "cueAng", "isCorr", "classified",
               "exclusion_reason", "opposite_cueAngIdx", "n_train_per_class",
               "delay_mean_conf_real", "delay_mean_conf_shuf"], trows)

    write_csv(out / "per_cue_delay.csv",
              ["cueAngIdx", "n_trials", "delay_mean_accuracy", "delay_mean_confidence"],
              [[f"{l:g}", v[0], f"{v[1]:.4f}", f"{v[2]:.4f}"] for l, v in sorted(per_cue.items())])

    make_figure(out / "part1_confidence.png", grid, c_ok, conf_sh[done], acc, acc_sh,
                lab_ok, pref, delay)

    summary = dict(
        session=session.name,
        n_trials_in_file=n_trials_all, n_trials_classified=int(done.sum()),
        n_trials_excluded={r: int(np.sum(reason == r)) for r in set(reason) if r},
        n_units_in_file=n_units_all, n_units_used=int(unit_keep.sum()),
        n_units_below_1000_spikes_in_file=n_low,
        n_time_points=T, n_shuffles=R,
        delay_mean_accuracy_real=acc_delay,
        delay_mean_accuracy_shuffled_mean=(float(acc_sh[:, delay].mean()) if R > 0 and delay.any() else None),
        delay_mean_confidence_real=float(c_ok[:, delay].mean()) if delay.any() else None,
        preferred_cue=float(pref),
        diagnostic_empirical_p_delay_accuracy_vs_shuffles=diag_p,
        diagnostic_note=("Single-session permutation check, NOT the paper's test "
                         "(paper: sign-rank across sessions/time). Minimum attainable "
                         f"p with {R} shuffles = {1/(R+1):.3f}." if R > 0 else None),
        n_fits_hitting_iteration_limit=n_nonconv,
        runtime_min=round((time.time() - t_start) / 60, 2),
        params=params,
        assumptions=[
            "Boxcar centred on each sample time (paper does not state alignment).",
            "Ridge logistic, Lambda=1/n, bias unpenalised (fitclinear defaults). Solver "
            f"used: {solver_used}. The authors' solver setting is not reported; "
            "'fitclinear' mode assumes they kept MATLAB defaults (SGD for >100 units). "
            "SGD emulation follows the documented defaults; sample order, learn-rate "
            "halving and early stopping internals are approximations.",
            "Class balancing: larger class randomly subsampled once per test trial "
            "(and once per shuffle repetition), shared across time points.",
            "Shuffle: training labels permuted after balancing; one permutation per "
            "test trial per repetition, fixed across time points.",
            "z-score uses ddof=1 (MATLAB zscore); zero-variance cells set to 0.",
            "Paper's <1000-spike unit exclusion cannot be recomputed from trial "
            "epochs; no extra exclusion unless --min-spikes is given.",
            "Opposite location derived from cueAng (+180 deg), verified per session.",
        ],
    )
    with open(out / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2, default=str)

    print()
    log("DONE")
    print(f"    trials classified        : {int(done.sum())} / {n_trials_all}")
    print(f"    units used               : {int(unit_keep.sum())}")
    print(f"    delay-mean accuracy      : {acc_delay:.3f}  (paper: per-session range 0.59-0.89)")
    if R > 0:
        print(f"    shuffled delay accuracy  : {acc_sh[:, delay].mean():.3f}  (expect ~0.50)")
        print(f"    diagnostic perm. p       : {diag_p:.3f}  (min possible {1/(R+1):.3f})")
    print(f"    preferred cue            : {pref:g}")
    print("    per-cue delay accuracy   : " +
          ", ".join(f"{l:g}:{v[1]:.2f}" for l, v in sorted(per_cue.items())))
    print(f"    outputs                  : {out}")
    print(f"    runtime                  : {(time.time() - t_start)/60:.1f} min")


if __name__ == "__main__":
    main()
