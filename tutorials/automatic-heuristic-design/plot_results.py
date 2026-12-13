#!/usr/bin/env python3
"""Render the Quick run's selected-single comparisons from its saved test results."""

import argparse
from dataclasses import dataclass
from html import escape
import json
import math
from pathlib import Path
import re
from statistics import mean


ROOT = Path(__file__).resolve().parent
RESULT = ROOT / "results" / "quick-42" / "test.json"
FIGURE = ROOT / "images" / "quick-paired.svg"
DAY_NAME = re.compile(r"test-n(\d+)-(clustered|corridor|mixed)-u(\d+)-d\d+-(.+)")
TREATMENTS = {
    "unchanged": "unchanged",
    "drift": "location drift",
    "churn-05": "5% churn",
    "churn-15": "15% churn",
}

INK = "#172635"
MUTED = "#4d6072"
COLD = "#15656d"
WARM = "#a44722"


@dataclass(frozen=True)
class Day:
    customers: int
    layout: str
    utilization: int
    treatment: str
    cold: float
    warm: float


def paired_days():
    report = json.loads(RESULT.read_text(encoding="utf-8"))
    results = {row["name"]: row for row in report["results"]}
    selected = results["selected_single"]
    baseline = results["baseline"]
    trials = report["trials"]
    changes = selected["paired_change_pct"]
    selected_plans = selected["evaluation"]["observations"]
    baseline_plans = baseline["evaluation"]["observations"]

    by_day = {}
    for trial, change, candidate, reference in zip(
        trials, changes, selected_plans, baseline_plans, strict=True
    ):
        candidate_cost, reference_cost = candidate["cost"], reference["cost"]
        if candidate_cost is None or reference_cost is None or reference_cost <= 0 or change is None:
            raise ValueError(f"{trial['id']} needs two checked, comparable costs")
        checked_change = 100 * (candidate_cost / reference_cost - 1)
        if not math.isclose(change, checked_change, rel_tol=0, abs_tol=1e-10):
            raise ValueError(f"{trial['id']} paired change differs from the checked costs")

        name = trial["instance_name"]
        match = DAY_NAME.fullmatch(name)
        if not match:
            raise ValueError(f"unrecognized test day {name}")
        customers, layout, utilization, treatment = match.groups()
        if int(customers) != trial["customers"]:
            raise ValueError(f"{name} customer count differs from trial metadata")
        starts = by_day.setdefault((int(customers), layout, int(utilization), TREATMENTS[treatment]), {})
        if trial["warm"] in starts:
            raise ValueError(f"{name} repeats a start type")
        starts[trial["warm"]] = checked_change

    days = [Day(*day, starts[False], starts[True]) for day, starts in by_day.items()]
    if [day.customers for day in days] != [40, 40, 80, 80, 160, 160]:
        raise ValueError("the Quick figure expects two days at each of 40, 80 and 160 customers")
    return days


def percent(value):
    return ("0.00%" if value == 0 else f"{value:+.2f}%").replace("-", "−")


def text(x, y, value, size, *, color=INK, weight=400, anchor="start"):
    return (
        f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
        f'font-weight="{weight}" text-anchor="{anchor}">{escape(value)}</text>'
    )


def line(x1, y1, x2, y2, color, *, width=1, dash=None):
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
        f'stroke="{color}" stroke-width="{width}"{dash_attr}/>'
    )


def marker(x, y, warm):
    if warm:
        return (
            f'<path d="M {x:.2f} {y - 7} l 7 7 -7 7 -7 -7 z" '
            f'fill="{WARM}" stroke="#fff" stroke-width="1.5"/>'
        )
    return f'<circle cx="{x:.2f}" cy="{y}" r="6" fill="{COLD}" stroke="#fff" stroke-width="1.5"/>'


def render(days):
    changes = [change for day in days for change in (day.cold, day.warm)]
    cheaper = sum(change < 0 for change in changes)
    ties = sum(change == 0 for change in changes)
    costlier = len(changes) - cheaper - ties
    average = percent(mean(changes))
    half_steps = max(1, math.ceil(2 * max(abs(change) for change in changes)))
    limit = half_steps / 2

    chart_left, chart_right = 312, 788
    chart_top, chart_bottom = 222, 607
    cold_column, warm_column = 866, 948

    def chart_x(change):
        return chart_left + (change + limit) * (chart_right - chart_left) / (2 * limit)

    description = [
        f"Quick profile, search seed 42. The frozen selected single policy is compared with "
        f"the AILS-II baseline on {len(changes)} matched trials. "
        f"Negative values indicate lower cost. Mean {average}. "
        f"{cheaper} cheaper, {ties} tied, {costlier} costlier.",
        *(
            f"{day.customers} customers, {day.layout}, {day.utilization}% fleet utilization, "
            f"{day.treatment}. Cold {percent(day.cold)}. Warm {percent(day.warm)}."
            for day in days
        ),
    ]

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="724" viewBox="0 0 1000 724" '
        'role="img" aria-labelledby="chart-title chart-desc">',
        '<title id="chart-title">Routing cost change by test day</title>',
        f'<desc id="chart-desc">{escape(" ".join(description))}</desc>',
        '<rect x="1" y="1" width="998" height="722" rx="18" fill="#ffffff" stroke="#c7d5df"/>',
        '<g font-family="system-ui, -apple-system, Segoe UI, sans-serif">',
        text(36, 34, "QUICK PROFILE  /  SEARCH SEED 42", 12, color=COLD, weight=700),
        text(36, 72, "Routing cost change by test day", 34, weight=730),
        text(37, 100, "Frozen selected single policy vs. AILS-II baseline", 16, color=MUTED),
        marker(795, 94, False),
        text(809, 99, "Cold start", 13, weight=650, color=COLD),
        marker(888, 94, True),
        text(902, 99, "Warm start", 13, weight=650, color=WARM),
        '<rect x="35" y="120" width="930" height="51" rx="8" fill="#eaf3f3"/>',
        text(53, 153, average, 25, weight=740, color=COLD),
        text(166, 151, f"mean change across {len(changes)} matched trials", 15),
        text(946, 151, f"{cheaper} cheaper  ·  {ties} tied  ·  {costlier} costlier", 15, anchor="end"),
        text(38, 207, "DISPATCH DAY", 12, color=MUTED, weight=700),
        text(chart_left, 207, "← Cheaper", 13, color=MUTED),
        text(chart_right, 207, "Costlier →", 13, color=MUTED, anchor="end"),
        text(cold_column, 207, "COLD", 12, color=COLD, weight=750, anchor="end"),
        text(warm_column, 207, "WARM", 12, color=WARM, weight=750, anchor="end"),
    ]

    for group in range(3):
        top = chart_top + group * 131
        svg.extend(
            [
                f'<rect x="35" y="{top}" width="930" height="119" rx="8" fill="#f3f6f9"/>',
                line(122, top + 60, 950, top + 60, "#dce5ec"),
                text(77, top + 59, str(days[2 * group].customers), 22, weight=750, anchor="middle"),
                text(77, top + 76, "customers", 11, color=MUTED, anchor="middle"),
            ]
        )

    for step in range(-half_steps, half_steps + 1):
        tick = step / 2
        x = chart_x(tick)
        if tick == 0:
            svg.append(line(x, chart_top, x, chart_bottom, "#52697b", width=1.7, dash="5 5"))
        else:
            svg.append(line(x, chart_top, x, chart_bottom, "#d4dee7"))
        label = "0" if tick == 0 else f"{tick:+.1f}".replace("-", "−")
        svg.append(text(round(x, 2), 628, label, 12, color=MUTED, weight=700, anchor="middle"))

    for index, day in enumerate(days):
        y = chart_top + (index // 2) * 131 + (index % 2) * 60 + 30
        cold_x, warm_x = chart_x(day.cold), chart_x(day.warm)
        svg.extend(
            [
                text(132, y - 3, day.layout.capitalize(), 15, weight=720),
                text(132, y + 15, f"{day.utilization}% utilization · {day.treatment}", 11, color=MUTED),
                line(cold_x, y - 10, warm_x, y + 10, "#8295a6", width=1.5),
                marker(cold_x, y - 10, False),
                marker(warm_x, y + 10, True),
                text(cold_column, y + 5, percent(day.cold), 15, color=COLD, weight=680, anchor="end"),
                text(warm_column, y + 5, percent(day.warm), 15, color=WARM, weight=680, anchor="end"),
            ]
        )

    svg.extend(
        [
            text((chart_left + chart_right) // 2, 654, "Cost change vs. baseline (%)", 14, weight=650, anchor="middle"),
            line(36, 672, 964, 672, "#dae4ed"),
            text(36, 694, "Change = 100 × (selected cost ÷ baseline cost − 1).", 12, color=MUTED),
            text(964, 694, "Utilization = total demand ÷ total fleet capacity.", 12, color=MUTED, anchor="end"),
            "</g>",
            "</svg>",
        ]
    )
    return "\n".join(svg) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify the committed SVG without writing it")
    args = parser.parse_args()
    generated = render(paired_days()).encode("utf-8")
    if args.check:
        if not FIGURE.is_file() or FIGURE.read_bytes() != generated:
            parser.exit(1, f"{FIGURE.relative_to(ROOT)} is stale. Run python3 plot_results.py.\n")
        return
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    FIGURE.write_bytes(generated)


if __name__ == "__main__":
    main()
