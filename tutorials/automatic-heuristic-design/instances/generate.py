#!/usr/bin/env python3
# Generator portions adapted from vrp-craft (Copyright 2026 Dietmar Wolz, MIT).
"""Regenerate the bundled dispatch inputs using only the Python standard library."""

import argparse
from collections import defaultdict, deque
from hashlib import sha256
from itertools import pairwise
import json
import math
from pathlib import Path
import random
from zipfile import ZipFile


DIRECTORY = Path(__file__).resolve().parent
SIZES = (40, 80, 160, 320)
LAYOUTS = ("clustered", "mixed", "corridor")
TARGETS = (86, 91, 97)
CHANGES = ("unchanged", "drift", "churn-05", "churn-15")
CAPACITY = 500
DEPOT = (5000, 5000)
TEST_BASE_SEED = 4_900_000
TRAIN_MANIFEST = "cabcae54853b43450ea5f62f7e5f4588066a27ae88be8335e4d6a62a1dd94884"
SELECTION_MANIFEST = "89416795de3cd6a6a06b93ae7e8e839d3646c71ac188e62a6d70c89f13188ae3"


def digest(data):
    return sha256(data).hexdigest()


def read_verified(archive, member, expected):
    data = archive.read(member)
    if digest(data) != expected:
        raise ValueError(f"{member} SHA-256 mismatch")
    return data


def write_bundle(split, bundle):
    path = DIRECTORY / f"{split}.json"
    path.write_text(json.dumps({"partition": split, **bundle}, indent=2) + "\n", encoding="utf-8")


def archived_bundle(archive, split, fingerprint, quick_indices):
    root = f"work/cross/{split}/"
    manifest = json.loads(read_verified(archive, f"{root}inputs/stage6-manifest.json", fingerprint))
    days = []
    for day in manifest["days"]:
        instance = read_verified(archive, f"{root}inputs/{day['instance']}", day["instance_sha256"])
        prior_name = Path(day["repriced_prior"]).name
        prior = read_verified(archive, f"{root}priors/{prior_name}", day["repriced_prior_sha256"])
        read_verified(archive, f"{root}inputs/{day['previous']}", day["previous_sha256"])
        days.append({
            "id": day["case_id"], "series": day["series"], "generator_seed": day["generator_seed"],
            "customers": day["customers"], "fleet": day["fleet"], "capacity": day["capacity"],
            "depot": day["depot"], "prior_cost": day["warm_reference_cost"],
            "previous_sha256": day["previous_sha256"], "instance_sha256": day["instance_sha256"],
            "prior_sha256": day["repriced_prior_sha256"], "instance": instance.decode("ascii"),
            "prior": prior.decode("ascii"),
        })
    indices = {day["id"]: index for index, day in enumerate(days)}
    first_two_seeds = set(manifest["seeds"][:2])
    schedule = []
    for entry in manifest["schedule"]:
        index = indices[entry["case_id"]]
        tier = "study"
        if index in quick_indices and entry["seed"] in first_two_seeds:
            tier = "smoke" if index == quick_indices[0] else "quick"
        schedule.append({**entry, "tier": tier})
    return {"source_manifest_sha256": fingerprint, "days": days, "schedule": schedule}


# The fresh generator adapts the archived crossed-dispatch-v1 geometry, complementary
# loads, history sweep and equal-demand repricing. Each series has a history day and
# one scored day, with the treatment assigned by its fixed position in the schedule.
def layout_sampler(layout, rng):
    centers = [(rng.randint(1300, 8700), rng.randint(1300, 8700)) for _ in range(5)]
    bend = rng.uniform(0.5, 1.5)
    angle = rng.uniform(0, math.tau)
    width = rng.uniform(140, 360)
    spread = rng.uniform(420, 900)

    def sample():
        if layout == "corridor":
            along = rng.uniform(-4400, 4400)
            across = rng.gauss(800 * math.sin(along * bend / 2400), width)
            x = DEPOT[0] + along * math.cos(angle) - across * math.sin(angle)
            y = DEPOT[1] + across * math.cos(angle) + along * math.sin(angle)
        elif layout == "mixed" and rng.random() < 0.50:
            x, y = rng.uniform(50, 9950), rng.uniform(50, 9950)
        else:
            cx, cy = rng.choice(centers)
            x, y = rng.gauss(cx, spread), rng.gauss(cy, spread)
        return round(x), round(y)
    return sample


def unique_coordinate(sample, used):
    while True:
        coord = sample()
        if coord not in used:
            used.add(coord)
            return coord


def make_history(n, target, sample, rng):
    ids = list(range(2, n + 2))
    rng.shuffle(ids)
    demands = {}
    for a, b in zip(ids[::2], ids[1::2]):
        low = rng.randint(17, (target - 1) // 2)
        demands[a], demands[b] = low, target - low
    used = {DEPOT}
    return {key: (*unique_coordinate(sample, used), demands[key]) for key in sorted(ids)}


def distance(nodes, a, b):
    x, y, _ = nodes[a]
    xx, yy, _ = nodes[b]
    squares = (x - xx) ** 2 + (y - yy) ** 2
    # floor(sqrt(squares) + 1/2), computed exactly for integer coordinates.
    return (math.isqrt(4 * squares) + 1) // 2


def history_routes(customers, target):
    low, high = defaultdict(list), defaultdict(list)
    for key, (_, _, demand) in customers.items():
        if 2 * demand < target:
            low[demand].append(key)
        else:
            high[target - demand].append(key)
    pairs = []
    for demand, ids in sorted(low.items()):
        available = set(high[demand])
        for a in ids:
            b = min(available, key=lambda node: (distance(customers, a, node), node))
            available.remove(b)
            pairs.append((a, b))

    def angle(pair):
        (ax, ay, _), (bx, by, _) = (customers[key] for key in pair)
        return math.atan2(ay + by - 2 * DEPOT[1], ax + bx - 2 * DEPOT[0])

    pairs.sort(key=angle)
    nodes = {1: (*DEPOT, 0), **customers}
    routes = []
    for offset in range(0, len(pairs), 5):
        remaining = {node for pair in pairs[offset:offset + 5] for node in pair}
        route = [1]
        while remaining:
            chosen = min(remaining, key=lambda node: (distance(nodes, route[-1], node), node))
            route.append(chosen)
            remaining.remove(chosen)
        routes.append(route[1:])
    return routes


def change_day(history, treatment, sample, rng):
    customers = history.copy()
    used = {DEPOT, *((x, y) for x, y, _ in customers.values())}
    n = len(customers)
    if treatment == "drift":
        for key in rng.sample(sorted(customers), n * 3 // 10):
            x, y, demand = customers[key]

            def drift():
                return round(rng.gauss(x, 210)), round(rng.gauss(y, 210))

            customers[key] = (*unique_coordinate(drift, used), demand)
    elif treatment.startswith("churn"):
        pct = int(treatment.split("-")[1])
        for new_id, old_id in enumerate(rng.sample(sorted(customers), pct * n // 100), n + 2):
            demand = customers.pop(old_id)[2]
            customers[new_id] = (*unique_coordinate(sample, used), demand)
    return customers


def instance_text(case_id, customers):
    rows = [f"NAME : {case_id}", "TYPE : CVRP", f"DIMENSION : {len(customers) + 1}",
            "EDGE_WEIGHT_TYPE : EUC_2D", f"CAPACITY : {CAPACITY}", "NODE_COORD_SECTION",
            f"1 {DEPOT[0]} {DEPOT[1]}"]
    rows.extend(f"{key} {x} {y}" for key, (x, y, _) in sorted(customers.items()))
    rows.extend(("DEMAND_SECTION", "1 0"))
    rows.extend(f"{key} {demand}" for key, (_, _, demand) in sorted(customers.items()))
    rows.extend(("DEPOT_SECTION", "1", "-1", "EOF"))
    return "\n".join(rows) + "\n"


def route_file(customers, routes):
    flat = [node for route in routes for node in route]
    if len(routes) * 10 != len(customers) or sorted(flat) != sorted(customers):
        raise ValueError("unmatched fleet or customers in synthetic prior")
    nodes = {1: (*DEPOT, 0), **customers}
    cost = 0
    rows = ["AILS-ROUTES 1 external-ids"]
    for index, route in enumerate(routes, 1):
        if not route or sum(customers[key][2] for key in route) > CAPACITY:
            raise ValueError("infeasible synthetic prior tour")
        cost += sum(distance(nodes, a, b) for a, b in pairwise([1, *route, 1]))
        rows.append(f"route {index} " + " ".join(map(str, route)))
    return "\n".join([*rows, f"cost {cost}"]) + "\n", cost


def fresh_day(n, layout, target, index, treatment):
    seed = TEST_BASE_SEED + index * 1000
    series = f"test-n{n}-{layout}-u{target}"
    case_id = f"{series}-d1-{treatment}"
    sample = layout_sampler(layout, random.Random((seed << 8) | 2))
    history = make_history(n, target, sample, random.Random((seed << 8) | 1))
    customers = change_day(history, treatment, sample, random.Random((seed << 8) | 3))
    routes = history_routes(history, target)
    previous, _ = route_file(history, routes)

    # Map departures to sorted arrivals of equal demand. This keeps tour loads fixed.
    arrivals = defaultdict(deque)
    for key in sorted(customers.keys() - history.keys()):
        arrivals[customers[key][2]].append(key)
    replacements = {}
    for key in sorted(history.keys() - customers.keys()):
        replacements[key] = arrivals[history[key][2]].popleft()
    repriced = [[replacements.get(key, key) for key in route] for route in routes]
    prior, cost = route_file(customers, repriced)
    instance = instance_text(case_id, customers)
    return {
        "id": case_id, "series": series, "generator_seed": seed,
        "customers": n, "fleet": n // 10, "capacity": CAPACITY, "depot": 1,
        "prior_cost": cost, "previous_sha256": digest(previous.encode("ascii")),
        "instance_sha256": digest(instance.encode("ascii")),
        "prior_sha256": digest(prior.encode("ascii")), "instance": instance, "prior": prior,
    }


def fresh_test_bundle():
    # Two layouts per quick-profile size; the twelve study series cover all cells.
    quick_indices = {0, 2, 3, 5, 6, 7}
    days, schedule = [], []
    for size_index, n in enumerate(SIZES):
        for layout_index, layout in enumerate(LAYOUTS):
            index = size_index * len(LAYOUTS) + layout_index
            target = TARGETS[(size_index + layout_index) % len(TARGETS)]
            day = fresh_day(n, layout, target, index, CHANGES[index % len(CHANGES)])
            days.append(day)
            tier = "smoke" if index == 0 else "quick" if index in quick_indices else "study"
            for start in ("cold", "warm"):
                schedule.append({"case_id": day["id"], "seed": 49001 + index, "start": start, "tier": tier})
    return {"generator": "fresh-crossed-dispatch-v1", "days": days, "schedule": schedule}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="optionally repack the recovered Stage 6 evidence ZIP")
    args = parser.parse_args()
    if args.archive:
        with ZipFile(args.archive) as archive:
            for split, fingerprint, quick_indices in (
                ("train", TRAIN_MANIFEST, (0, 3, 10, 13)),
                ("selection", SELECTION_MANIFEST, (0, 2, 11, 13)),
            ):
                write_bundle(split, archived_bundle(archive, split, fingerprint, quick_indices))
    write_bundle("test", fresh_test_bundle())


if __name__ == "__main__":
    main()
