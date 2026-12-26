"""Count support by objective separately from counts of permission changes."""

import csv
from collections import Counter, defaultdict
from io import StringIO
from itertools import combinations

from scripts.r38_refine import masks

from . import contract as c

CORE = {"shipper", "consignee", "cargo_canvas"}


def _disjoint(a, b):
    return any(a[hi] <= b[lo] or b[hi] <= a[lo] for hi, lo in (("x2", "x1"), ("y2", "y1")))


def _track(counts, name, items):
    def mark(key, n=1):
        counts[name + "/" + key] += n

    mark("present" if items[0]["used"] else "absent" if items[0]["used"] is False else "unknown")
    used = [item for item in items if item["used"]]
    if not used:
        return
    mark("occupied_slots", len(used))
    n = sum(v["x_start"] is not None for v in used)
    mark("starts", n)
    for k in ("header", "body"):
        for b in (True, False):
            mark(k + ("/drawn" if b else "/open"), sum(v[k] is b for v in used[1:]))
    if items[-1]["used"] is not None:
        mark("closed_positive")
        if n == len(used):
            mark("closed_starts")
            if all(v[k] is not None for v in used[1:] for k in ("header", "body")):
                mark("closed_binary")


def metrics(t):
    counts = Counter(pages=1)
    typed = set()
    positioned = []
    for slot in t["regions"]:
        m, v = slot["mask"], slot["values"]
        counts["active"] += any(m.values())
        for field in c.REGION:
            counts["region/" + field] += m[field]
        counts["sides"] += sum(m[b] for b in c.BORDERS)
        counts["boxes"] += all(m[x] for x in masks.XY)
        both = m["region_kind"] and m["semantic_role"]
        if m["region_kind"]:
            counts["kind/" + v["region_kind"]] += 1
        if all(m[x] for x in masks.XY):
            if m["semantic_role"]:
                counts["positioned/" + v["semantic_role"]] += 1
            if m["semantic_role"] != m["region_kind"]:
                counts["positioned_one_type"] += 1
            if both and v["region_kind"] != "freight_unspecified":
                counts["positioned_specific"] += 1
        if both:
            typed.add(v["semantic_role"])
            counts["typed"] += 1
            if all(m[x] for x in masks.XY):
                positioned.append(v)
        if all(m[x] for x in (*c.INHERITED, "caption_placement")):
            counts["complete_nonborder"] += 1
            counts["complete_reduced"] += all(m[b] for b in c.BORDERS)
        for child, family, _ in c.FAMILIES:
            counts["partial/" + family] += m[family] and not m[child]
    counts["typed_box"] = len(positioned)
    counts["core_typed"] = int(typed >= CORE)
    counts["core_positioned"] = int({v["semantic_role"] for v in positioned} >= CORE)
    counts["distinct_role_pairs"] = sum(
        a["semantic_role"] != b["semantic_role"] and _disjoint(a, b)
        for a, b in combinations(positioned, 2)
    )
    counts["bounds"] = sum(map(len, t["bounds"].values()))
    counts["aspect_ratio"] = int(t["page"]["mask"]["aspect_ratio"])
    for k, v in t["conditioning"]["values"].items():
        if v is not None:
            counts["conditioning/" + k + "/" + str(v)] += 1
    for name, slots in t["tables"].items():
        _track(counts, name, [token["values"] for token in slots])
    return counts


class Coverage:
    def __init__(self):
        self.by_group = defaultdict(Counter)
        self.bills = defaultdict(set)
        self.shipments = defaultdict(set)
        self.pages = Counter()

    def add(self, index, target, events):
        counts = metrics(target)
        for event in events:
            counts["delta/" + event["rule"] + "/" + event["path"][-1]] += 1
        for metric, n in counts.items():
            if not n:
                continue
            for lane, role in (
                ("all", "all"),
                ("all", index["role"]),
                (index["annotation_lane"], index["role"]),
            ):
                key = lane, role, metric
                self.by_group[key][index["isolation_group_id"]] += n
                self.bills[key].add(index["pdf_id"])
                self.shipments[key].add(index["split_group_id"])
                self.pages[key] += 1

    def summary(self):
        k = ("all", "all", "pages")
        return dict(
            pages=self.pages[k],
            bills=len(self.bills[k]),
            shipment_groups=len(self.shipments[k]),
            isolation_groups=len(self.by_group[k]),
        )

    def csv(self):
        out = StringIO()
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            [
                "lane",
                "sheets",
                "measure",
                "observations",
                "pages",
                "bills",
                "shipment_groups",
                "isolation_groups",
                "largest_group_observations",
            ]
        )
        for k, g in sorted(self.by_group.items()):
            writer.writerow(
                [
                    *k,
                    g.total(),
                    self.pages[k],
                    len(self.bills[k]),
                    len(self.shipments[k]),
                    len(g),
                    max(g.values()),
                ]
            )
        return out.getvalue().encode()
