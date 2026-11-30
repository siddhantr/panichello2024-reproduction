from scipy.io import loadmat
import numpy as np

data = loadmat("210921.mat")

spks = data["spks"]
tc = data["tc"].ravel()
cue = data["cueAng"].ravel()
cue_idx = data["cueAngIdx"].ravel()
correct = data["isCorr"].ravel()

print("=== Shapes ===")
print("spks:", spks.shape)
print("tc:", tc.shape)
print("cueAng:", cue.shape)
print("cueAngIdx:", cue_idx.shape)
print("isCorr:", correct.shape)

print("\n=== Time coordinate ===")
print("First 10:", tc[:10])
print("Last 10:", tc[-10:])
print("Differences:", np.unique(np.round(np.diff(tc), 6))[:20])

print("\n=== Spike data ===")
print("Data type:", spks.dtype)
print("Min:", np.nanmin(spks))
print("Max:", np.nanmax(spks))
print("Mean:", np.nanmean(spks))
print("Fraction nonzero:", np.count_nonzero(spks) / spks.size)

print("\n=== Cue labels ===")
print("Unique cueAng:", np.unique(cue))
print("Unique cueAngIdx:", np.unique(cue_idx))
print("Unique isCorr:", np.unique(correct))

print("\n=== Trial accuracy ===")
print("Mean isCorr:", np.nanmean(correct))
