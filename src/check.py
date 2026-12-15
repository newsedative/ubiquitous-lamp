"""Read exported UTF-8 CSVs back and independently check all rows."""

import argparse
import json
from pathlib import Path
import duckdb


def path_sql(p):
    return chr(39) + str(p).replace("'", "''") + chr(39)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def audit(data, out, history=None):
    con = duckdb.connect()
    run = con.execute
    run(f"""SET threads=5; SET memory_limit='4GB';
       CREATE TEMP TABLE catalog AS SELECT item_id AS i,microcat_id AS m,region_id AS r
       FROM read_parquet({path_sql(data/'catalog.parquet')});
    """)
    report = {}
    for suffix in ("", "_extra"):
        source = data / f"requests{suffix}.parquet"
        if suffix and not (out / "answer_extra.csv").exists():
            continue
        file = out / f"answer{suffix}.csv"
        with file.open("r", encoding="utf-8") as f:
            check(f.readline().rstrip("\r\n") == "request_id,item_ids", "Invalid CSV header")
        run(f"""
          CREATE OR REPLACE TEMP TABLE req AS SELECT request_id AS id,user_id AS u,
              anchor_item_id AS a,m,r FROM read_parquet({path_sql(source)})
              LEFT JOIN catalog ON anchor_item_id=i;
          CREATE TEMP TABLE submitted{suffix} AS SELECT request_id AS id,coalesce(item_ids,'') AS ids
              FROM read_csv({path_sql(file)}, header=true,all_varchar=true,delim=',');
          CREATE OR REPLACE TEMP VIEW ans AS FROM submitted{suffix};
        """)
        count = run("SELECT count(*) FROM req").fetchone()[0]
        check(
            run("SELECT count(*),count(DISTINCT id) FROM ans").fetchone() == (count, count),
            "Wrong count",
        )
        check(
            not run("""SELECT 1 FROM req FULL JOIN ans USING(id)
              WHERE ids IS NULL OR a IS NULL OR m IS NULL OR r IS NULL LIMIT 1""").fetchone(),
            "Invalid keys",
        )
        check(
            not run("""SELECT 1 FROM ans WHERE ids<>'' AND
           NOT regexp_full_match(ids,'-?[0-9]+( -?[0-9]+){0,9}') LIMIT 1""").fetchone(),
            "Bad ID list",
        )
        run("""CREATE OR REPLACE TEMP TABLE rec AS
               SELECT id,unnest(string_split(ids,' '))::INTEGER AS i FROM ans WHERE ids<>'';""")
        check(
            not run("SELECT 1 FROM rec GROUP BY id,i HAVING count(*)>1 LIMIT 1").fetchone(),
            "Duplicates",
        )
        check(
            not run("""SELECT 1 FROM req q JOIN rec s USING(id) LEFT JOIN catalog c ON c.i=s.i
              WHERE s.i=q.a OR c.i IS NULL OR q.m IS DISTINCT FROM c.m OR q.r IS DISTINCT FROM c.r
              LIMIT 1""").fetchone(),
            "Invalid anchor or catalog match",
        )
        if history:
            check(
                not run(
                    f"""SELECT 1 FROM read_parquet({path_sql(history)}) e
                   JOIN (SELECT u,i FROM rec JOIN req USING(id)) x ON e.user_id=x.u AND e.item_id=x.i
                   WHERE e.event_type='first_text_message' AND e.event_time_offset_us<0 LIMIT 1"""
                ).fetchone(),
                "Earlier message found",
            )
        else:
            check(
                not run("""WITH available AS (SELECT m,r,count(*)-1 n FROM catalog GROUP BY m,r),
                          sizes AS (SELECT id,count(i) AS k FROM ans LEFT JOIN rec USING(id) GROUP BY id)
                          SELECT 1 FROM req JOIN sizes USING(id) JOIN available USING(m,r)
                          WHERE k<>least(10,n) LIMIT 1""").fetchone(),
                "Unexplained short list",
            )
        if history:
            check(
                not run(
                    f"""WITH few AS (
              SELECT id,u,a,m,r,IF(ids='',0,len(string_split(ids,' '))) AS n
              FROM req JOIN ans USING(id) WHERE len(string_split(ids,' '))<10),
              contacts AS (select distinct user_id u,item_id i from read_parquet({path_sql(history)})
                where event_type='first_text_message' and event_time_offset_us<0),
              options AS (SELECT id,count(*) AS available FROM few JOIN catalog USING(m,r)
                          ANTI JOIN contacts USING(u,i) WHERE i<>a GROUP BY id)
              SELECT 1 FROM few LEFT JOIN options USING(id) WHERE n<>coalesce(available,0) LIMIT 1"""
                ).fetchone(),
                "Not all available items returned",
            )
        if suffix:
            check(
                not run("FROM submitted EXCEPT FROM submitted_extra").fetchone(),
                "Different predictions",
            )
        else:
            check(file.stat().st_size <= 5_000_000, "Stepik size exceeded")
        report[file.name] = dict(
            requests=count,
            items=run("SELECT count(*) FROM rec").fetchone()[0],
            bytes=file.stat().st_size,
            earlier_messages_checked=bool(history),
            short=run("""SELECT id,ids FROM ans WHERE len(string_split(ids,' '))<10
                             ORDER BY id""").fetchall()[:20],
        )
    print(report)
    (out / "checks.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("output"))
    p.add_argument("--history", help="History path/glob to check prior messages at cutoff 0")
    audit(**vars(p.parse_args()))
