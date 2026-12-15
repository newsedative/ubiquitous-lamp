"""Export feature names and within-model estimates for the final fitted trees."""

from model import load, np, Path
import sys, csv

folder = Path(sys.argv[1])
cat, full, recent = load(folder, folder / "recent")
names = Path(__file__).with_name("features.txt").read_text().splitlines()


def percent(array):
    return array / array.sum() * 100.0


importance = np.column_stack(
    [
        percent(cat.get_feature_importance(thread_count=1)),
        percent(full.feature_importance(importance_type="gain")),
        percent(recent.feature_importance(importance_type="gain")),
    ]
)
assert len(names) == len(importance)
with (folder / "importance.csv").open("w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(
        ["index", "expression", "cat_prediction_change_pct", "rank_gain_pct", "recent_gain_pct"]
    )
    for k in np.argsort(-importance[:, 0]):
        writer.writerow([k + 1, names[k], *[round(v, 5) for v in importance[k]]])
