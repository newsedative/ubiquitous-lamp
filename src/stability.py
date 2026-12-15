"""Sensitivity of the reranker on the first-stage model's top 28."""

from blend import *


def compare(w, root):
    m, pair = load(root / "short")
    per = {}
    for d in (-3, -2, -1):
        a = rows(w, d)
        z = np.load(root / "long" / f"pred{d}.npy")
        # Map saved candidate order to the feature file.
        xkey = ids(a["k"], a["i"])
        ykey = ids(z[:, 0], z[:, 1])
        ix = np.argsort(xkey)
        j = ix[np.searchsorted(xkey[ix], ykey)]
        assert np.array_equal(xkey[j], ykey)
        ps = []
        for i in range(0, len(j), 40000):
            x = np.ascontiguousarray(a[j[i : i + 40000]]["x"])
            ps.append(
                np.column_stack(
                    [
                        m.predict(x, prediction_type="RawFormulaVal", thread_count=2),
                        pair.predict(x, num_threads=2),
                    ]
                )
            )
        short = np.vstack(ps)
        v = 0.5 * z[:, 4] + 0.75 * z[:, 5]
        scores = {
            "base": v,
            "half_rank": 0.75 * z[:, 4] + 0.375 * z[:, 5],
            "more_rank": 0.25 * z[:, 4] + 1.125 * z[:, 5],
            "rank_only": z[:, 5],
            "bag25": v * 0.75 + 0.25 * (0.5 * short[:, 0] + 0.75 * short[:, 1]),
            "bag50": v * 0.5 + 0.5 * (0.5 * short[:, 0] + 0.75 * short[:, 1]),
            "bag_cat": v + 0.2 * short[:, 0],
            "bag_pair": v + 0.4 * short[:, 1],
        }
        per[d] = {n: float(measure(z, q).mean()) for n, q in scores.items()}
        print(d, per[d], flush=True)
    (root / "stability.json").write_text(json.dumps(per, indent=2))


if __name__ == "__main__":
    compare(Path(sys.argv[1]), Path(sys.argv[2]))
