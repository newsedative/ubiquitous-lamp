"""End-to-end test including a short list and an empty category."""

from pathlib import Path
import tempfile, shutil, subprocess, sys
import duckdb
import numpy as np
import csv


def exercise(engine, weights):
    root = Path(__file__).resolve().parents[1] / "src"
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        src = base / "data"
        work = base / "work"
        out = base / "output"
        for folder in src, work, out:
            folder.mkdir()
        shutil.copy(engine, work / "engine")
        for filename in ["cat.cbm", "lambda.txt", "interest.txt", "config.json"]:
            if (weights / filename).is_file():
                shutil.copy(weights / filename, out / filename)
        (out / "recent").mkdir()
        shutil.copy(weights / "recent" / "lambda.txt", out / "recent")
        con = duckdb.connect()

        def dump(name, query):
            con.execute(f"COPY ({query}) TO '{src / (name+'.parquet')}' (FORMAT parquet)")

        dump(
            "catalog",
            """select i::integer item_id,if(i=8,3,2) microcat_id,(i%3)::int location_id,
        if(i=9,4,1) region_id from range(1,10) t(i)""",
        )
        dump(
            "history",
            """select u user_id,i item_id,e event_type, t::bigint*1000000 event_time_offset_us,
        m microcat_id,i%3 location_id,r region_id from (values
        (11,1,'view',-86405,2,1),(11,2,'first_text_message',-86400,2,1),
        (11,3,'first_text_message',-15,2,1),(11,1,'view',-1,2,1),
        (11,4,'favorite',-50,2,1),(11,4,'first_text_message',0,2,1),
        (21,2,'view',-94000,2,1),(21,3,'view',-92000,2,1),(22,9,'view',-21,2,4),
        (11,5,'first_text_message',-300000,3,4)) as t(u,i,e,t,m,r)""",
        )
        request = """select 'r_11_1' request_id,11 user_id,1 anchor_item_id,-1000000::bigint anchor_view_offset_us"""
        dump("requests", request)
        dump("requests_extra", request + " union all select 'r_22_9',22,9,-21000000")
        con.close()

        def run(script, *args):
            subprocess.run([sys.executable, str(root / script), *map(str, args)], check=True)

        run("prepare.py", src, src / "history.parquet", work, "all")
        t = np.fromfile(work / "goals.bin", dtype="i4").reshape(-1, 6)
        assert t[:, :4].tolist() == [[11, 1, 2, -1], [11, 1, 3, -1]]
        run("infer.py", work, out, src, 1, "--extra")
        run("check.py", "--data", src, "--out", out, "--history", src / "history.parquet")
        with (out / "answer_extra.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        assert set(rows[0]["item_ids"].split()) == {"4", "6", "7"}
        assert rows[1]["item_ids"] == ""
        print("Parquet to CSV passed")


if __name__ == "__main__":
    exercise(Path(sys.argv[1]), Path(sys.argv[2]))
