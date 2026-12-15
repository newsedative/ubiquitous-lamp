"""Descriptive statistics only. Predictions are never changed by this step."""

import sys
import duckdb
from pathlib import Path
import json

out = Path(sys.argv[1])
data = Path(sys.argv[2])
history = Path(sys.argv[3])
db = duckdb.connect()
db.execute("set threads=3;set memory_limit='1GB';set enable_progress_bar=false")
db.execute(
    """create temp table rec as select user_id as u,i::int as i,ordinality as pos
 from read_csv(?,header=true,all_varchar=true,delim=',') join read_parquet(?) using(request_id),
 unnest(string_split(item_ids,' ')) with ordinality t(i,ordinality) where item_ids<>''""",
    [str(out / "answer.csv"), str(data / "requests.parquet")],
)
db.execute(
    """create temp table known as select distinct user_id as u,item_id as i
 from read_parquet(?) h semi join (select distinct i from rec) q on h.item_id=q.i
 where event_time_offset_us<0""",
    [str(history)],
)
c = db.execute("""select count(*) as recommendations, count(distinct r.i) as distinct_items,
count(k.u) as previously_seen, count(*) filter(where g.i is null) as no_history,
count(k.u) filter(where pos=1) as first_previously_seen, count(*) filter(where g.i is null and pos=1) as first_no_history
 from rec r left join known k using(u,i) left join (select distinct i from known) g on r.i=g.i""")
stats = dict(zip([a[0] for a in c.description], c.fetchone()))
print(stats)
(out / "coverage.json").write_text(json.dumps(stats, indent=2))
