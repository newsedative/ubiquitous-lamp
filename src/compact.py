"""Keep every available positive and a reproducible subset of negatives for training."""

from pathlib import Path
import numpy as np
import sys

nfeat = len(Path(__file__).with_name("features.txt").read_text().splitlines())
dtype = np.dtype(
    [
        ("k", "i4"),
        ("i", "i4"),
        ("y", "i4"),
        ("n", "i4"),
        ("u", "i4"),
        ("a", "i4"),
        ("x", "f4", (nfeat,)),
    ]
)


def rows(w, d):
    f = w / f"{d}.rows"
    assert f.stat().st_size > 0 and f.stat().st_size % dtype.itemsize == 0
    return np.memmap(f, mode="r", dtype=dtype)


def key(a):
    h = (
        a["i"].astype("u4") * np.uint32(2654435761)
        ^ a["u"].astype("u4") * np.uint32(2246822519)
        ^ a["a"].astype("u4") * np.uint32(747796405)
    )
    return ((h ^ (h >> 16)) * np.uint32(2246822519)).astype("f8") / 2**32


def compress(w, d):
    a = rows(w, d)
    f = w / f"{d}.train"
    match = np.bincount(a["k"], weights=(a["y"] == 1))[a["k"]] > 0
    x = key(a)
    pick = np.flatnonzero((a["y"] == 1) | ((a["y"] == 0) & ((x < 0.13) | ((x < 0.235) & match))))
    idx = pick[np.lexsort((a["i"][pick], a["k"][pick]))]
    with f.with_suffix(".partial").open("wb") as stream:
        for start in range(0, len(idx), 32000):
            a[idx[start : start + 32000]].tofile(stream)
    f.with_suffix(".partial").replace(f)
    print(d, len(a), len(idx), int((a["y"] == 1).sum()), flush=True)


if __name__ == "__main__":
    compress(Path(sys.argv[1]), int(sys.argv[2]))
