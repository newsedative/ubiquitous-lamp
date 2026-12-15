"""Re-run the selected combined model with production score(), using held-out goals."""

from diagnose import *

w, root = map(Path, sys.argv[1:3])
report = {}
segments = {}
base = json.loads((root / "long" / "results.json").read_text())
for d in (-3, -2, -1):
    part, details = verify(w, root / "long", d, root / "short")
    np.save(root / f"details{d}.npy", details)
    day = base[str(d)]["v5"]
    hits = sum(x[2] for x in part.values())
    assert sum(x[3] for x in part.values()) == day["hits100"]
    report[d] = dict(
        queries=len(details),
        ndcg_10=float(details[:, 2].mean()),
        hits10=hits,
        recall_100=day["recall_100"],
        segments=part,
    )
    for k, data in part.items():
        segments[k] = [int(i) for i in np.add(segments.get(k, [0] * 4), data)]
    print(d, report[d], flush=True)
q = sum(x["queries"] for x in report.values())
pooled = dict(queries=q, segments=segments, hits10=sum(v[2] for v in segments.values()))
for k in ["ndcg_10", "recall_100"]:
    pooled[k] = sum(x["queries"] * x[k] for x in report.values()) / q
report["pooled"] = pooled
print(pooled, flush=True)
(root / "selected.json").write_text(json.dumps(report, indent=2))
