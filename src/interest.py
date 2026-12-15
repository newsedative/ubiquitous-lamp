"""Secondary objective. Future views and favourites are training labels only."""

from model import *


def ids(u, i):
    return u.astype("u4").astype("u8") << 32 | i.astype("u4").astype("u8")


def auxlabels(w):
    # Limit the label scan to the same user/day cohorts.
    log = np.memmap(w / "events.bin", mode="r", dtype="i4").reshape(-1, 7)
    goal = np.fromfile(w / "goals.bin", dtype="i4").reshape(-1, 6)
    parts = {d: [] for d in range(-12, 0)}
    for j in range(0, len(log), 800000):
        z = log[j : j + 800000]
        x = z[(z[:, 2] >= -12 * 86400) & (z[:, 3] != 2)]
        if len(x):
            d = x[:, 2] // 86400
            for day in np.unique(d):
                t = x[d == day, :4]
                parts[int(day)].append(t.copy())
    for d, blocks in parts.items():
        a = np.concatenate(blocks)
        seen = goal[goal[:, 3] == d, 0]
        a = a[np.isin(a[:, 0], seen)]
        pairs = ids(a[:, 0], a[:, 1])
        u, inv = np.unique(pairs, return_inverse=True)
        counts = np.bincount(inv)
        fav = np.bincount(inv, weights=a[:, 3])
        np.savez(w / f"aux{d}.npz", k=u, n=counts.astype("i4"), f=fav.astype("i4"))
        print("aux", d, len(u), flush=True)


def labels(a, w, d):
    t = np.load(w / f"aux{d}.npz")
    b = ids(a["u"], a["i"])
    k = t["k"]
    pos = np.minimum(len(k) - 1, np.searchsorted(k, b))
    return np.where(k[pos] == b, t["n"][pos] + 2 * t["f"][pos], 0)


def train_aux(w, out, days, threads):
    picks = []
    target = []
    for d in days:
        a = np.memmap(w / f"{d}.train", mode="r", dtype=dtype)
        z = labels(a, w, d)
        # Oversample future interactions for the auxiliary objective only.
        h = key(a)
        sel = (a["y"] > 0) | (h < 0.065) | ((z > 0) & (h < 0.13))
        picks.append(np.flatnonzero(sel))
        target.append(np.where(a["y"][sel] > 0, 3, np.minimum(z[sel], 2)))
    y = np.concatenate(target)
    x = np.empty((len(y), nfeat), dtype="f4")
    off = 0
    for d, idx in zip(days, picks):
        a = np.memmap(w / f"{d}.train", mode="r", dtype=dtype)
        for j in range(0, len(idx), 16000):
            t = a[idx[j : j + 16000]]
            x[off : off + len(t)] = t["x"]
            off += len(t)
    print("samples", len(y), np.bincount(y), flush=True)
    wt = np.array([1.0, 0.72, 1.55, 1.45])[y]
    m = lgb.LGBMClassifier(
        n_estimators=170,
        max_bin=80,
        num_leaves=28,
        min_child_samples=80,
        learning_rate=0.072,
        reg_lambda=2.0,
        colsample_bytree=0.66,
        n_jobs=threads,
        force_col_wise=True,
        verbosity=-1,
    )
    m.fit(x, y > 0, sample_weight=wt)
    m.booster_.save_model(str(out / "interest.txt"))


def extra_predict(m, x, threads):
    return m.predict(np.ascontiguousarray(x), raw_score=True, num_threads=threads)


if __name__ == "__main__":
    w = Path(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(exist_ok=True, parents=True)
    if sys.argv[3] == "labels":
        auxlabels(w)
    else:
        train_aux(w, out, list(range(-12, int(sys.argv[3]) + 1)), int(sys.argv[4]))
