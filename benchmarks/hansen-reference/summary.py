"""Summarize the paired Case 4 benchmark.

    python3 summary.py [TEAMS.jsonl]

Reads results/teams.jsonl by default and writes summary.json and
team-scores.csv next to the input.
"""
import csv
import json
import sys
from pathlib import Path
from statistics import median

source = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "results" / "teams.jsonl"
root = source.parent
rows = list(map(json.loads, source.read_text().splitlines()))
arms = ("rust", "cpp", "python")
groups = {(r["backend"], r["hansen_reference"], r["root"]): r for r in rows}
assert len(rows) == len(groups) == 36
matches = 0
for seed in range(1, 7):
    ref = [groups[arm, True, seed] for arm in arms]
    for lanes in zip(*(r["lanes"] for r in ref), strict=True):
        a, b, c = lanes
        assert all(a[k] == b[k] == c[k] for k in ("seed", "x", "aep_gwh", "evaluations"))
        matches += 1

summary = dict(exact_reference_lanes=matches, groups=len(rows), retries=sum(len(r["lanes"]) for r in rows),
               evaluations=sum(l["evaluations"] for r in rows for l in r["lanes"]))
for arm in arms:
    active = [groups[arm, False, i] for i in range(1, 7)]
    reference = [groups[arm, True, i] for i in range(1, 7)]
    gains = [b["aep_gwh"] - a["aep_gwh"] for a, b in zip(active, reference, strict=True)]
    def stats(rs):
        return dict(
            median_aep=median(r["aep_gwh"] for r in rs),
            best_aep=max(r["aep_gwh"] for r in rs),
            median_wall_s=median(r["group_s"] for r in rs),
            median_calls_per_retry=median(l["evaluations"] for r in rs for l in r["lanes"]),
            min_calls_per_retry=min(l["evaluations"] for r in rs for l in r["lanes"]),
            max_calls_per_retry=max(l["evaluations"] for r in rs for l in r["lanes"]),
            median_nonobjective_us=median(
                1e6 * sum(l["solve_s"]-l["objective_s"] for l in r["lanes"])
                / sum(l["evaluations"] for l in r["lanes"]) for r in rs),
        )
    summary[arm] = dict(active=stats(active), reference=stats(reference),
                        paired_median_gain=median(gains), paired_wins=sum(g > 0 for g in gains))
(root/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
with (root/"team-scores.csv").open("w",newline="") as f:
    fields=("root","backend","hansen_reference","aep_gwh","group_s","calls","population","spacing_m")
    writer=csv.DictWriter(f,fields)
    writer.writeheader()
    for r in sorted(rows,key=lambda r:(r["root"],r["backend"],r["hansen_reference"])):
        writer.writerow({**{f:r[f] for f in fields[:5]}, "calls":sum(l["evaluations"] for l in r["lanes"]),
                         "population":r["lanes"][0]["population"],"spacing_m":r["validation"]["min_spacing_m"]})
print(json.dumps(summary,indent=2))
