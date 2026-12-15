"""Choose an interest-model weight on earlier days and report the last day separately."""

from interest import *


def compare(w, out, threads):
    table = {}
    first, pair = load(out)
    aux = lgb.Booster(model_file=str(out / "interest.txt"))
    for d in (-3, -2, -1):
        a = rows(w, d)
        ns = sizes(a["k"])
        ends = np.r_[0, np.cumsum(ns)]
        logs = []
        for j in range(0, len(ns), 480):
            sl = slice(ends[j], ends[min(j + 480, len(ns))])
            block = a[sl]
            cat = first.predict(
                np.ascontiguousarray(block["x"]),
                prediction_type="RawFormulaVal",
                thread_count=threads,
            )
            start, n, order = shortlist(block, cat, 28)
            idx = (order + start[:, None])[order < n[:, None]]
            q = block[idx]
            x = np.ascontiguousarray(q["x"])
            rank = pair.predict(x, num_threads=threads)
            other = extra_predict(aux, x, threads)
            logs.append(
                np.column_stack(
                    [
                        q["k"],
                        q["i"],
                        q["n"],
                        q["y"] > 0,
                        cat[idx],
                        rank,
                        other,
                        q["x"][:, 116],
                        q["x"][:, 144],
                        q["u"],
                    ]
                )
            )
        z = np.concatenate(logs)
        np.save(out / f"pred{d}.npy", z)
        table[d] = summarize(z)
        print(d, table[d], flush=True)
    (out / "blends.json").write_text(json.dumps(table, indent=2))


def measure(z, v):
    # Sort within every query, never across queries.
    ns = sizes(z[:, 0])
    beg = np.cumsum(ns) - ns
    rows = np.repeat(np.arange(len(ns)), ns)
    col = np.arange(len(z)) - beg[rows]
    pad = np.full((len(ns), 28), -np.inf)
    pad[rows, col] = v
    best = np.argsort(-pad, axis=1, kind="stable")[:, :10]
    hits = np.zeros_like(pad)
    hits[rows, col] = z[:, 3]
    return (
        np.take_along_axis(hits, best, axis=1)
        @ discount
        / ideal[np.minimum(10, z[beg, 2].astype(int))]
    )


def summarize(z):
    scores = {}
    for k in (0.0, 0.2, 0.45, 0.8):
        v = 0.5 * z[:, 4] + 0.75 * z[:, 5] + k * z[:, 6]
        scores[str(k)] = float(measure(z, v).mean())
    return scores


if __name__ == "__main__":
    compare(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
