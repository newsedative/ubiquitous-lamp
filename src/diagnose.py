"""Recompute validation relevance directly from the independent daily label table."""

from model import *


def verify(w, folder, d, recent=None):
    target = np.fromfile(w / "goals.bin", dtype="i4").reshape(-1, 6)
    target = target[target[:, 3] == d]
    queries = {}
    for u, a, i, day, cold, personal in target:
        queries.setdefault((u, a), {})[i] = "personal" if personal else "cold" if cold else "new"
    pred = load(folder, recent)
    a = rows(w, d)
    n = sizes(a["k"])
    ends = np.r_[0, np.cumsum(n)]
    report = {k: [0, 0, 0, 0] for k in ("personal", "new", "cold")}
    details = []
    for j in range(0, len(n), 360):
        k = min(j + 360, len(n))
        block = a[ends[j] : ends[k]]
        p, s = score(pred, block, 3)
        for t in range(j, k):
            start = ends[t] - ends[j]
            chunk = block[start : start + n[t]]
            row = chunk[0]
            tg = queries.pop((row["u"], row["a"]))
            for name in tg.values():
                report[name][0] += 1
            order = np.argsort(-s[start : start + n[t]], kind="stable")
            dcg = 0.0
            for pos, id in enumerate(chunk["i"][order]):
                if id not in tg:
                    continue
                h = report[tg[id]]
                h[1] += int(pos == 0)
                h[2] += int(pos < 10)
                h[3] += int(pos < 100)
                if pos < 10:
                    dcg += discount[pos]
            details.append((row["u"], row["a"], dcg / ideal[min(len(tg), 10)]))
    assert not queries
    v = np.array(details)
    value = v[:, 2].mean()
    if recent is None:
        expected = json.loads((folder / "results.json").read_text())[str(d)]["v5"]["ndcg_10"]
    else:
        expected = json.loads((folder.parent / "stability.json").read_text())[str(d)]["bag_pair"]
    assert abs(value - expected) < 1e-8
    return report, v


if __name__ == "__main__":
    w = Path(sys.argv[1])
    root = Path(os.environ.get("VALIDATION_MODELS", w))
    summary = {}
    results = []
    for tag in sys.argv[2:]:
        data = []
        summary[tag] = {}
        for day in [-3, -2, -1]:
            report, v = verify(w, root / tag, day)
            summary[tag][day] = report
            data.append(v)
        results.append(np.vstack(data))
    if len(results) == 2:
        a, b = results
        assert np.array_equal(a[:, :2], b[:, :2])
        ids, k = np.unique(a[:, 0], return_inverse=True)
        agg = np.bincount(k, weights=b[:, 2] - a[:, 2])
        den = np.bincount(k)
        rng = np.random.default_rng(42)
        samples = []
        for _ in range(100):
            idx = rng.integers(len(ids), size=(20, len(ids)))
            samples.extend(agg[idx].sum(1) / den[idx].sum(1))
        summary["delta"] = {
            "mean": float(agg.sum() / den.sum()),
            "ci": np.quantile(samples, [0.025, 0.975]).tolist(),
        }
    print(summary)
    (root / "by_segment.json").write_text(json.dumps(summary, indent=2))
