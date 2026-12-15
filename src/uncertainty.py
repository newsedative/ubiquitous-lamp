"""Paired validation comparisons, preserving the buyer as the sampling unit."""

from blend import measure, sizes
import numpy as np
from pathlib import Path
import sys, json

folder = Path(sys.argv[1])
stats = json.loads((folder / "selected.json").read_text())
pieces = []
for day in (-3, -2, -1):
    z = np.load(folder / "long" / f"pred{day}.npy")
    valid = np.load(folder / f"details{day}.npy")
    counts = sizes(z[:, 0])
    rows = np.cumsum(counts) - counts
    assert np.array_equal(valid[:, 0], z[rows, 9])
    m = measure(z, 0.5 * z[:, 4] + 0.75 * z[:, 5])
    c = measure(z, z[:, 4])
    assert abs(valid[:, 2].mean() - stats[str(day)]["ndcg_10"]) < 1e-8
    pieces.append(np.column_stack([valid[:, 0], valid[:, 2], m, c]))
allq = np.vstack(pieces)
buyers, k = np.unique(allq[:, 0], return_inverse=True)
den = np.bincount(k)
values = np.column_stack([allq[:, 1], allq[:, 1] - allq[:, 2], allq[:, 1] - allq[:, 3]])
agg = np.array([np.bincount(k, weights=v) for v in values.T]).T
rng = np.random.default_rng(42)
samples = []
for b in range(100):
    idx = rng.integers(len(buyers), size=(20, len(buyers)))
    w = np.stack([np.bincount(x, minlength=len(buyers)) for x in idx])
    samples.append((w @ agg) / (w @ den)[:, None])
lo, hi = np.quantile(np.vstack(samples), [0.025, 0.975], axis=0)
out = dict(queries=len(allq), buyers=len(buyers), replicates=2000)
for i, n in enumerate(["selected", "selected_minus_long", "selected_minus_cat"]):
    out[n] = {"estimate": float(values[:, i].mean()), "lower": float(lo[i]), "upper": float(hi[i])}
print(out)
(folder / "uncertainty.json").write_text(json.dumps(out, indent=2))
