"""Integration checks with a real temporal split and a tiny artificial catalogue."""

from compact import Path, dtype, np, sys
import subprocess, tempfile, os

engine = Path(sys.argv[1]).resolve()
day = 86400
features = (Path(__file__).resolve().parents[1] / "src" / "features.txt").read_text().splitlines()


def run(path, cut, additional, goal=3):
    data = [
        (1, 1, -day - 2, 0, 2, 4, 5),
        (1, 2, -day - 4, 2, 2, 4, 5),
        (1, 4, -day - 6, 1, 1, 4, 5),
        (2, 4, -day - 123, 0, 1, 4, 5),
        (2, 3, -day - 120, 0, 2, 4, 5),
        (1, 6, -day - 10, 0, 2, 4, 6),
        (2, 7, -day - 119, 0, 2, 3, 5),
    ]
    np.array(additional + data, dtype="i4").tofile(path / "events.bin")
    np.array([(1, 1, goal, -1, 0, 0)], dtype="i4").tofile(path / "goals.bin")
    np.array([(1, 1, -day - 2)], dtype="i4").tofile(path / "requests.bin")
    np.array(
        [(1, 2, 4, 5), (2, 2, 4, 5), (3, 2, 4, 5), (4, 1, 4, 5), (6, 2, 4, 6), (7, 2, 3, 5)],
        dtype="i4",
    ).tofile(path / "catalog.bin")
    env = os.environ.copy()
    env.pop("EXTRA", None)
    v = subprocess.run(
        [str(engine), str(path), str(cut), str(cut), "1", "140"],
        env=env,
        check=True,
        capture_output=True,
    )
    return (
        np.fromfile(path / "-1.rows", dtype=dtype) if cut else np.frombuffer(v.stdout, dtype=dtype)
    )


with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    x = run(root, -1, [(1, 3, -day, 2, 2, 4, 5)])
    y = run(
        root,
        -1,
        [
            (1, 6, -day, 2, 2, 4, 6),
            (2, 1, -10, 0, 2, 4, 5),
            (2, 4, -60, 2, 1, 4, 5),
            (1, 3, -1, 1, 2, 4, 5),
            (99, 111, -day, 0, 1, 4, 5),
        ],
        6,
    )
    assert set(x["i"]) == {3, 6} and set(x["i"][x["y"] == 1]) == {3}
    assert set(y["i"][y["y"] == 1]) == {6}
    np.testing.assert_array_equal(x["i"], y["i"])
    np.testing.assert_array_equal(x["x"], y["x"])
    assert x["x"][x["i"] == 3, features.index("s.ne")][0] > 0
    assert x["x"][x["i"] == 3, features.index("s.walk")][0] > 0
    z = run(root, 0, [(1, 3, -10, 2, 2, 4, 5), (1, 6, 0, 2, 2, 4, 6)])
    assert list(z["i"]) == [6]
    z = run(root, 0, [(1, 3, -10, 2, 1, 6, 5), (1, 6, -5, 2, 2, 4, 6)])
    assert z["y"].tolist() == [-1]
    print("All checks passed")
