"""Recompute the aggregate using the number of eligible requests per day."""

import json, sys
from pathlib import Path

w = Path(sys.argv[1])
prior = json.loads(Path(__file__).with_name("v4.json").read_text())
summary = {"v4": prior["pooled"]}
for j in sys.argv[2:]:
    path = w / j / "results.json"
    table = json.loads(path.read_text())
    for method in ("retrieval", "cat", "v5"):
        rows = []
        for d in ("-3", "-2", "-1"):
            r = table[d][method]
            assert (r["queries"], r["targets"]) == (prior[d]["queries"], prior[d]["targets"])
            rows.append(r)
        n = sum(r["queries"] for r in rows)
        long = sum(r["long_n"] for r in rows)
        summary[j + "_" + method] = dict(
            queries=n,
            long_n=long,
            ndcg_10=sum(r["queries"] * r["ndcg_10"] for r in rows) / n,
            recall_100=sum(r["queries"] * r["recall_100"] for r in rows) / n,
            long_ndcg=sum(r["long_n"] * r["long_ndcg"] for r in rows) / long,
            hits10=sum(r["hits10"] for r in rows),
            new10=sum(r["new10"] for r in rows),
        )
print(json.dumps(summary, indent=2))
(w / "summary.json").write_text(json.dumps(summary, indent=2))
