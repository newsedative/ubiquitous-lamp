import sys, duckdb, numpy as np
from pathlib import Path

src, history, w = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
w.mkdir(exist_ok=True, parents=True)
db = duckdb.connect()
q = db.execute
q("set threads=5;set memory_limit='4GB';set enable_progress_bar=false")


def dump(name, query):
    r = q(query)
    with open(w / (name + ".bin"), "wb") as f:
        while True:
            t = r.fetch_df_chunk(256)
            if not len(t):
                break
            t.to_numpy(dtype=np.int32).tofile(f)
    print(name, f.name, flush=True)


def path(p):
    return "'" + str(p).replace("'", "''") + "'"


q(
    f"""create view h as select user_id u,item_id i,event_time_offset_us//1000000 t,
 case event_type when 'view' then 0 when 'favorite' then 1 when 'first_text_message' then 2 else error('event') end e,
 microcat_id m,coalesce(region_id,(-2147483648)::int) r, location_id l from read_parquet({path(history)})"""
)
assert not q(
    f"select 1 from read_parquet({path(history)}) where event_time_offset_us%1000000<>0 limit 1"
).fetchone()
dump("events", "select * from h where t<0")
dump(
    "catalog",
    f"select item_id,microcat_id,region_id,location_id from {path(src/'catalog.parquet')} where region_id is not null",
)
for suffix in ["", "_extra"]:
    if suffix and not (src / "requests_extra.parquet").exists():
        continue
    dump(
        "requests" + suffix,
        f"select user_id,anchor_item_id,anchor_view_offset_us//1000000 from {path(src/('requests'+suffix+'.parquet'))} order by request_id",
    )
if "predict" in sys.argv:
    sys.exit()
q("""create table views as
 select u,m,r,-((-t-1)//86400) d,arg_max(i,t order by i asc) a
 from h where e=0 and t>= -12*86400-21600 and t< -86400 and (-t-1)%86400<21600 and r<>-2147483648
 group by u,m,r,-((-t-1)//86400)""")
q(
    """create table msgs as select distinct u,m,r,-((-t-1)//86400+1) d,i from h where e=2 and t>= -12*86400 and t<0;
create table goals as select distinct u,a,i,d from msgs join views using(u,m,r,d) where i<>a;
create table state as select i,min(t) since from h semi join goals using(i) group by i;
create table seen as select u,i,min(t) first_t,min(t) filter(e=2) first_msg from h semi join goals using(u,i) group by u,i;
create table goal as select u,a,i,d,(since>=d*86400)::int unseen,(first_t<d*86400)::int personal from goals join state using(i) join seen using(u,i) where first_msg>=d*86400;"""
)
print(
    q(
        "select d,count(*),count(distinct (u,a)),sum(unseen),sum(personal) from goal group by d order by d"
    ).fetchall()
)
dump("goals", "select * from goal order by d,u,a,i")
