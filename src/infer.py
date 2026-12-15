"""Generate one ranked list per requested ID without storing the full feature matrix."""

import csv, subprocess, time, sys, os, duckdb
from model import np, Path, load, score, dtype, shortlist


def run(w, out, src, threads, extra):
    tic = time.monotonic()

    def ids(suffix):
        return [
            r[0]
            for r in duckdb.connect()
            .execute(
                "select request_id from read_parquet(?) order by request_id",
                [str(src / f"requests{suffix}.parquet")],
            )
            .fetchall()
        ]

    # Match the ordering used by prepare.py when it encodes request IDs.
    main = ids("")
    allq = ids("_extra") if extra else main
    model = load(out, out / "recent")
    result = {}

    def consume(a):
        if not len(a):
            return
        _, pred = score(model, a, threads)
        first, sizes, best = shortlist(a, pred, 10)
        for j, t in enumerate(first):
            key = allq[a["k"][t]]
            if key in result:
                raise ValueError(key)
            take = t + best[j, : min(10, sizes[j])]
            result[key] = " ".join(map(str, a["i"][take].tolist())) if a["y"][t] >= 0 else ""

    env = os.environ.copy()
    if extra:
        env["EXTRA"] = "1"
    else:
        env.pop("EXTRA", None)
    with subprocess.Popen(
        [str(w.resolve() / "engine"), str(w), "0", "0", str(threads), "140"],
        stdout=subprocess.PIPE,
        env=env,
    ) as proc:
        pending = b""
        while True:
            block = proc.stdout.read(50000 * dtype.itemsize)
            if not block:
                break
            a = np.frombuffer(pending + block, dtype=dtype)
            # Keep the trailing query together across reads for correct ranking.
            k = len(a) - 1
            while k > 0 and a["k"][k - 1] == a["k"][-1]:
                k -= 1
            consume(a[:k])
            pending = a[k:].tobytes()
            if len(result) % 25000 < 365:
                print("ranked", len(result), round(time.monotonic() - tic, 1), flush=True)
        consume(np.frombuffer(pending, dtype=dtype))
        if proc.wait():
            raise RuntimeError("engine error")
    if len(result) != len(allq):
        raise RuntimeError("coverage")
    for suffix, keys in ([("", main), ("_extra", allq)] if extra else [("", main)]):
        file = out / f"answer{suffix}.csv"
        with file.open("w", encoding="utf-8", newline="") as stream:
            wr = csv.writer(stream, lineterminator="\n")
            wr.writerow(["request_id", "item_ids"])
            for rid in keys:
                wr.writerow([rid, result[rid]])
    print("elapsed", time.monotonic() - tic)


if __name__ == "__main__":
    run(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        Path(sys.argv[3]),
        int(sys.argv[4]),
        "--extra" in sys.argv,
    )
