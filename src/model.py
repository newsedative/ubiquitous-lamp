"""Chronological training and block-wise ranking."""

from compact import Path, dtype, key, nfeat, np, rows, sys
import gc, json, os, time
from catboost import CatBoostClassifier
import lightgbm as lgb

discount = 1 / np.log2(2 + np.arange(10))
ideal = np.r_[0, np.cumsum(discount)]


def sizes(k):
    return np.diff(np.r_[0, 1 + np.flatnonzero(k[1:] != k[:-1]), len(k)])


def train(w, out, start, end, threads, pair):
    days = list(range(start, end + 1))
    pick = []
    for d in days:
        a = np.memmap(w / f"{d}.train", mode="r", dtype=dtype)
        if pair:
            ok = np.bincount(a["k"], weights=(a["y"] == 1))[a["k"]] > 0
            ok &= (a["y"] == 1) | (key(a) < (0.16 if len(days) > 6 else 0.235))
        else:
            ok = (a["y"] == 1) | (key(a) < (0.082 if len(days) > 6 else 0.13))
        pick.append(np.flatnonzero(ok))
    total = sum(map(len, pick))
    print("training", days, "rank" if pair else "class", total, flush=True)
    x = np.empty((total, nfeat), dtype="f4")
    y = np.empty(total, dtype="i4")
    n = np.empty(total, dtype="i4")
    groups = []
    off = 0
    for d, idx in zip(days, pick):
        a = np.memmap(w / f"{d}.train", mode="r", dtype=dtype)
        groups.extend(sizes(a["k"][idx]))
        for z in range(0, len(idx), 16000):
            b = a[idx[z : z + 16000]]
            k = off + len(b)
            x[off:k] = b["x"]
            y[off:k] = b["y"]
            n[off:k] = b["n"]
            off = k
    del a, b, pick
    gc.collect()
    if pair:
        m = lgb.LGBMRanker(
            objective="lambdarank",
            n_estimators=155 if len(days) < 6 else 200,
            max_bin=80,
            learning_rate=0.062,
            num_leaves=28,
            min_child_samples=80,
            reg_lambda=2.0,
            colsample_bytree=0.66,
            n_jobs=threads,
            force_col_wise=True,
            verbosity=-1,
            lambdarank_truncation_level=11,
        )
        m.fit(x, y, group=groups)
        m.booster_.save_model(str(out / "lambda.txt"))
    else:
        m = CatBoostClassifier(
            iterations=235 if len(days) < 6 else 285,
            depth=7,
            learning_rate=0.096,
            border_count=96,
            rsm=0.68,
            l2_leaf_reg=3.0,
            random_seed=42,
            thread_count=threads,
            allow_writing_files=False,
            verbose=80,
        )
        m.fit(x, y, sample_weight=1 / ideal[np.minimum(n, 10)])
        m.save_model(str(out / "cat.cbm"))


def load(out, recent=None):
    models = CatBoostClassifier().load_model(str(out / "cat.cbm")), lgb.Booster(
        model_file=str(out / "lambda.txt")
    )
    if recent is not None:
        models += (lgb.Booster(model_file=str(recent / "lambda.txt")),)
    return models


def shortlist(a, pred, limit):
    ns = sizes(a["k"])
    start = np.cumsum(ns) - ns
    r = np.repeat(np.arange(len(ns)), ns)
    pad = np.full((len(ns), 140), -np.inf)
    pad[r, np.arange(len(a)) - start[r]] = pred
    order = np.argsort(-pad, axis=1, kind="stable")[:, :limit]
    return start, ns, order


def score(models, a, threads):
    cat, pair = models[:2]
    pred = cat.predict(
        np.ascontiguousarray(a["x"]), prediction_type="RawFormulaVal", thread_count=threads
    )
    # Only rerank the first 28 sorted by the classifier.
    start, ns, order = shortlist(a, pred, 28)
    ii = (order + start[:, None])[order < ns[:, None]]
    x = np.ascontiguousarray(a["x"][ii])
    extra = pair.predict(x, num_threads=threads)
    # Demote the remaining candidates while preserving their relative order.
    both = pred.copy() - 1000
    both[ii] = 0.5 * pred[ii] + 0.75 * extra
    if len(models) == 3:
        both[ii] += 0.4 * models[2].predict(x, num_threads=threads)
    return pred, both


def metrics(a, pred, labels):
    order = np.lexsort((a["i"], -pred, a["k"]))
    n = sizes(a["k"][order])
    start = np.cumsum(n) - n
    pos = np.arange(len(a)) - np.repeat(start, n)
    y = (a["y"][order] > 0).astype(float)
    head = a[order[start]]
    k = head["n"]
    nfound = np.add.reduceat(y * (pos < 100), start).astype(int)
    dcg = np.add.reduceat(y * (pos < 10) / np.log2(pos + 2), start)
    den = ideal[np.minimum(k, 10)]
    assert np.all(nfound <= k)
    assert np.array_equal(np.column_stack([head["u"], head["a"]]), labels)
    per = dcg / den
    m = head["x"][:, 144] >= 21
    seen = a["x"][:, 116][order]
    return dict(
        queries=len(n),
        misses=int(sum(nfound == 0)),
        targets=int(k.sum()),
        hits100=int(nfound.sum()),
        hits10=int(sum(y * (pos < 10))),
        new10=int(sum(y * (pos < 10) * (seen == 0))),
        recall_100=float(np.mean(nfound / k)),
        ndcg_10=float(np.mean(per)),
        long_ndcg=float(per[m].mean()),
        short_ndcg=float(per[~m].mean()),
        long_n=int(m.sum()),
        oracle=float(np.mean(ideal[np.minimum(nfound, 10)] / den)),
    )


def evaluate(w, out, threads):
    truth = np.fromfile(w / "goals.bin", dtype="i4").reshape(-1, 6)
    res = {}
    model = load(out)
    for d in [-3, -2, -1]:
        labels = np.unique(truth[truth[:, 3] == d, :2], axis=0)
        a = rows(w, d)
        ns = sizes(a["k"])
        ends = np.r_[0, np.cumsum(ns)]
        p, s = np.empty(len(a)), np.empty(len(a))
        for j in range(0, len(ns), 480):
            sl = slice(ends[j], ends[min(j + 480, len(ns))])
            p[sl], s[sl] = score(model, a[sl], threads)
        res[d] = {
            key: metrics(a, v, labels)
            for key, v in [("retrieval", -a["x"][:, 48]), ("cat", p), ("v5", s)]
        }
        print(d, res[d], flush=True)
        (out / "results.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    w = Path(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(exist_ok=True, parents=True)
    start, end = map(int, sys.argv[3:5])
    stage = sys.argv[5]
    threads = int(sys.argv[6])
    if stage == "eval":
        evaluate(w, out, threads)
    else:
        train(w, out, start, end, threads, stage == "rank")
