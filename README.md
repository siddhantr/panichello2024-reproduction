# Reproducing Panichello et al. (2024): intermittent rate coding in primate prefrontal working memory

An independent Python reproduction of

> Panichello, M. F., Jonikaitis, D., Oh, Y. J., Zhu, S., Trepka, E. B. & Moore, T. (2024).
> Intermittent rate coding and cue-specific ensembles support working memory.
> *Nature* 636, 422–429. https://doi.org/10.1038/s41586-024-08139-9

using the authors' public dataset (Dryad, doi:10.5061/dryad.kkwh70sct), plus a pilot extension that
applies persistent homology to the delay-period population code.

The original analyses were written in MATLAB, and only part of that pipeline is public
(https://github.com/panichem/SingleTrialDynamics). Here every step is re-implemented in Python. Each methodological
choice in the code is tagged `[PAPER]` (stated in the paper), `[FITCLINEAR]` (a MATLAB default the
paper's named implementation would use) or `[ASSUMPTION]` (not specified; my choice).

**Status:** all analyses so far are run on **one session (210921, monkey A; 445 correct trials, 135 units)**
of the 25 in the dataset. The paper's values below are pooled across all sessions, so they are a
reference for the scale of each effect, not a like-for-like test.

## Data

Download the session files (`yymmdd.mat`) from Dryad and place them in a folder of your choice.
They are not included here. Each file holds `spks` (trials × 1 ms bins × units, −500 to +1450 ms from cue onset),
`tc`, `cueAng`, `cueAngIdx` (8 locations) and `isCorr`.

## Pipeline

```
spike rasters (1 ms) ──► 100 ms boxcar, 10 ms steps
        │
        ▼
Part 1  leave-one-trial-out ridge logistic classifier, cue vs opposite cue, per time point
        → confidence = P(correct label); 50 label-shuffled null classifiers
        │
        ▼
Part 2  z-score confidence against the null → cluster-mass test → On / Off / incorrect states
        │
        ├──► Part 2b  tuning (η²) and population rate in On vs Off states (split-half labelling)
        └──► Part 3   cross-correlograms (CCGs) → cue-specific functional connectivity
```

```bash
pip install -r requirements.txt
python reproduction/part1_cue_classification.py /path/to/210921.mat --n-shuffles 50
```

## Results (session 210921)

### Part 1: cue decoding
| | this reproduction |
|---|---|
| mean delay accuracy (500–1400 ms) | 0.776 |
| shuffled-label classifiers (mean of 50) | 0.504 |

### Part 2: On/Off states (0–1400 ms)
| | reproduction (1 session) | paper (all sessions) |
|---|---|---|
| On states per trial, mean | 2.40 | 2.35 |
| Off states per trial, mean | 2.85 | 3.74 |
| On duration, mean / median (ms) | 218 / 170 | 192 / 150 |
| Off duration, mean / median (ms) | 143 / 100 | 146 / 100 |
| "incorrect" states per trial | 0.16 | 0.11 |

The match depends on the classifier solver. With >100 predictors, MATLAB's `fitclinear` defaults to SGD.
An earlier run with a different solver setting gave a null distribution so broad that almost no time point
could reach significance (0.13 On states per trial).

### Part 2b: what changes between On and Off states
| | reproduction | paper |
|---|---|---|
| tuning strength η², On | 0.207 (bias-corrected 0.186) | 0.082 |
| tuning strength η², Off | 0.053 (bias-corrected 0.035) | 0.007 |
| population rate vs baseline, On | z = 4.53 | > 0 (P < 0.001) |
| population rate vs baseline, Off | z = −0.95 | ≈ 0 (P = 0.192) |

The qualitative result holds: tuning is much stronger in On than in Off states (sign-rank P = 2.6 × 10⁻¹⁶), and
firing returns to baseline in Off states. Tuning is larger in both states than the paper reports, and Off-state
tuning is small but not zero (P ≈ 0.01 against a shuffle null).

### Part 3: cue-specific CCG connectivity, **not yet reproduced**
| | reproduction, window peak rule | reproduction, exact 25 ms jitter correction | paper |
|---|---|---|---|
| neuron pairs with a significant CCG | 0.42 % | 0.12 % | 1.36 ± 0.22 % |
| cue-specificity of connectivity, z vs relabelling null | 10.3 | 1.73 | > 0 (P = 1.2 × 10⁻⁵) |
| same, firing-rate-matched control | 4.16 | 0.48 | P < 0.001 |
| units both selective and connected | 1.9 % | 0 % | 10.4 % |

Fewer pairs pass than in the paper, and the cue-specific effect does not survive the jitter-corrected version.
This part used my own reconstruction of the jitter correction. The authors' `jitter.m` and `xcorr_gm.m` are in the
public SingleTrialDynamics repository, so porting them exactly is the next step.

## Extension: persistent homology of the delay code (pilot, `extension_tda/`)

The 8 cue locations lie on a circle, so if the population code is ring-like, the cue-conditioned activity should
have one dominant H₁ bar. The aim is to compare that loop in On vs Off states: if it survives in Off states the
code is attenuated, and if it disappears the code is lost from spiking activity.

- `sufficiency.py`, `suff2.py`: a check run before any topology, across all 25 sessions and three delay epochs. In a
  split-half 2-D projection it measures within-cue noise relative to ring radius (s/R) and whether held-out cue means
  fall in cyclic order. Output: `sufficiency_by_epoch.txt`.
- `pilot_ph.py`, `pilot_ph2.py`: Vietoris–Rips persistence (`ripser`) on held-out trials projected onto the cue
  subspace of the other half, with a label-shuffle null for the top H₁ bar.

Next steps: On/Off-resolved persistence, all sessions, and a comparison against ring-attractor and
activity-silent network models.

## Layout
```
reproduction/      Part 1 pipeline (Part 2, 2b and 3 scripts to be added)
exploratory/       first-pass scripts (decoding, shuffled controls, Off-state detection)
extension_tda/     persistent-homology pilot and sufficiency check
results/session_210921/   summary.json, figures and tables for each part
```

## Citation and data use
If you use the data, cite the paper and the Dryad DOI. The dataset authors ask to be informed of research use
(see the Dryad README).
