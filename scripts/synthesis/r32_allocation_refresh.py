"""Replay a near-equal load exchange on the original native binding graph.

Only fully quantified single groups with explicit physical rows and complete
numerical ownership may pass. Held attempts never modify a dataset.
"""

import argparse
import copy
import json
import re
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

from document_ocr.atomic import atomic_publish_json
from document_ocr.hashing import canonical_json_sha256, sha256_bytes, sha256_file
from document_ocr.label_schemas.bill_of_lading_r32 import project_printed_target
from document_ocr.spatial_inputs.paddle import text_view_digests
from document_ocr.synthesis.curated_physical import _role
from document_ocr.synthesis.paddle_templates import PaddleTemplateCatalog, read_pin

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data/curated/mpci-bl-r31-paddle-centroids-v1"
WORK = ROOT / "artifacts/synthesis-campaigns/r32-20261128/allocation-v2"
PLACE = "documentPatch.goodsItemDetails[0].splitGoodsPlacement"
QUANTITY = re.compile(
    r"documentPatch\.goodsItemDetails\[0\]\.splitGoodsPlacement\[(\d+)\]\.packageQuantity$"
)
MEASURE = {"gross_weight": "grossWeight", "net_weight": "netWeight", "volume": "volume"}
SCALE = {
    "kilogram": Decimal(1),
    "metric_tonne": Decimal(1000),
    "pound": Decimal(".45359237"),
    "cubic_metre": Decimal(1),
    "cubic_foot": Decimal(".028316846592"),
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def quantities(target):
    items = target["goodsItemDetails"]
    require(len(items) == 1, "multiple goods groups")
    contacts = target.get("containerInformation", [])
    groups = items[0].get("splitGoodsPlacement", [])
    ids = [e["equipmentIdentifier"] for e in contacts]
    require(len(ids) >= 2 and len(ids) == len(groups) == len(set(ids)), "incomplete allocation")
    q = {g["equipmentIdentifier"]: g.get("packageQuantity") for g in groups}
    require(
        set(ids) == set(q) and all(type(n) is int and n > 0 for n in q.values()),
        "incomplete allocation",
    )
    return ids, q


def revised(candidate, printed, seed):
    c = copy.deepcopy(candidate)
    t = c["target"]["documentPatch"]
    ids, q = quantities(t)
    public_ids, public_q = quantities(printed)
    require(q == public_q, "historical and published quantities differ")
    count = len(ids)
    require(len(t["goodsItemDetails"][0]["numberAndTypeOfPackages"]) == 1, "separate group ledger")
    groups = printed["goodsItemDetails"][0]["splitGoodsPlacement"]
    first = groups[0]["equipmentIdentifier"]
    require(
        q[first] == max(q.values()) and max(q.values()) - min(q.values()) == 1,
        "not first maximum near-equal",
    )
    hardware = [
        (e.get("sizeCategory"), e.get("typeCategory"), e.get("temperatureSetpoint"))
        for e in printed["containerInformation"]
    ]
    require(all(a == hardware[0] and all(a[:2]) for a in hardware), "non-exchangeable equipment")
    plan = c["scenario"]["provenance"]
    rows = plan.get("physicalRows")
    require(isinstance(rows, list) and len(rows) == count, "no independent row capacity ledger")
    old_ids, original_q = quantities(c["scenario"]["cargo"])
    eq_index = {x: i for i, x in enumerate(ids)}
    require(
        all(
            rows[i]["equipmentIdentifier"] == old_ids[i]
            and rows[i]["quantity"] == q[ids[i]] == original_q[old_ids[i]]
            for i in range(count)
        ),
        "private-row mapping differs",
    )
    # Swap one high and low packet; a hash-stratified low position avoids always moving to the last.
    dest = min(
        (x for x in public_ids if q[x] == min(q.values())),
        key=lambda x: canonical_json_sha256([seed, x]),
    )
    move = list(range(count))
    i, j = eq_index[first], eq_index[dest]
    move[i], move[j] = move[j], move[i]
    partner = {ids[i]: ids[move[i]] for i in range(count)}
    require(
        not any(k in c for k in ("declaredPackages", "migrationMissingMeasures")),
        "specialized numerical ledger",
    )
    require(
        not any(k in plan for k in ("privatePacking", "declaredPackages", "explicitPhysicalFacts")),
        "separate private packing or completion",
    )
    for i, other in enumerate(move):
        r, src = rows[i], rows[other]
        require(r["capacity"] == src["capacity"], "different row envelopes")
        require(
            r["quantity"] == r["shareNumerator"] and sum(q.values()) == r["shareDenominator"],
            "special row accounting",
        )
        require("grossWeight" in src["measures"], "private gross mass unavailable")
        for kind, budget in (("grossWeight", "payloadKg"), ("volume", "volumeM3")):
            m = src["measures"].get(kind)
            if m is not None and r["capacity"].get(budget) is not None:
                require(
                    Decimal(m["value"]) * SCALE[m["unit"]] <= Decimal(r["capacity"][budget]),
                    "capacity exceeded",
                )
    c["scenario"]["provenance"]["physicalRows"] = [
        {**rows[move[i]], "equipmentIdentifier": old_ids[i], "capacity": rows[i]["capacity"]}
        for i in range(count)
    ]
    printed_rows = c["physical"]["rows"]
    for name, seq in list(printed_rows.items()):
        require(
            isinstance(seq, list) and len(seq) == count and name in MEASURE.values(),
            "unreviewed physical series",
        )
        printed_rows[name] = [seq[j] for j in move]
    for scope, idmap in [
        (t, {x: x for x in ids}),
        (c["scenario"]["cargo"], dict(zip(old_ids, ids, strict=True))),
    ]:
        for item in scope["goodsItemDetails"][0]["splitGoodsPlacement"]:
            item["packageQuantity"] = q[partner[idmap[item["equipmentIdentifier"]]]]
    changes = c["scenario"]["replacements"].get(PLACE)
    if changes is not None:
        require(
            all(e["equipmentIdentifier"] in old_ids for e in changes),
            "unknown replacement identity",
        )
        c["scenario"]["replacements"][PLACE] = copy.deepcopy(
            c["scenario"]["cargo"]["goodsItemDetails"][0]["splitGoodsPlacement"]
        )
    edits = c["proof"]["edits"]
    groups = t["goodsItemDetails"][0]["splitGoodsPlacement"]
    owners = {}
    for e in edits:
        paths = [QUANTITY.fullmatch(p) for p in e["targetPaths"]]
        paths = [p for p in paths if p]
        if paths:
            # The old annotation graph sometimes attaches the same scalar cell to
            # aggregate and row paths. It can be a row witness only if its literal
            # number matches this row and demonstrably is NOT the shipment total.
            extra = [p for p in e["targetPaths"] if not QUANTITY.fullmatch(p)]
            require(
                len(paths) == 1
                and all(
                    p
                    == (
                        "documentPatch.goodsItemDetails[0]."
                        "numberAndTypeOfPackages[0].packageQuantity"
                    )
                    for p in extra
                ),
                "compound quantity owner",
            )
            idx = eq_index[groups[int(paths[0][1])]["equipmentIdentifier"]]
            if extra:
                require(
                    e["after"].isdigit() and int(e["after"]) == q[ids[idx]] < sum(q.values()),
                    "aggregate/row role unresolved",
                )
            owners[e["key"]] = ("quantity", idx)
    nested = c["blueprint"]["nestedBindings"]
    direct = {
        e["key"]: [e["key"]]
        for e in edits
        if not e["key"].startswith("v") and e["key"] not in nested
    }
    for key, children in (direct | nested).items():
        role = _role(key, [])
        generic = re.fullmatch(
            r"agent:(?:aux:)?container:(\d+):(?:weight_value|printed_weight)", key
        )
        if generic and role is None:
            direct_paths = {p for e in edits if e["key"] in children for p in e["targetPaths"]}
            # The printed noun "weight" does not by itself distinguish gross/net.
            if direct_paths == {"documentPatch.goodsItemDetails[0].grossWeight.value"}:
                role = ("grossWeight", int(generic[1]))
        if role and role[1] is not None:
            for child in children:
                require(child not in owners, "overlapping numeric fields")
                owners[child] = role
        elif re.search(
            r"row_(gross_weight|net_weight|volume)|container:\d+:.*(?:weight|volume|count|capacity|range)",
            key,
            re.I,
        ):
            require("tare" in key, "unsupported repeated row owner: " + key)
    require(
        {i for kind, i in owners.values() if kind == "quantity"} == set(range(count)),
        "not all row quantities bound",
    )
    by_role = defaultdict(list)
    for e in edits:
        if e["key"] in owners:
            by_role[owners[e["key"]]].append(e)
    old = copy.deepcopy(by_role)
    for (kind, idx), occ in by_role.items():
        if move[idx] == idx:
            continue
        counterpart = old.get((kind, move[idx]), [])
        require(len(occ) == len(counterpart), "asymmetric repetitions")
        for e, other in zip(occ, counterpart, strict=True):
            value = other["after"]
            require(
                bool(re.fullmatch(r"[0-9]+(?:[., ][0-9]+)*", value)), "compound unit expression"
            )
            if kind == "quantity":
                require(
                    int(value) == q[ids[move[idx]]], "quantity owner differs from private ledger"
                )
            else:
                require(
                    Decimal(value.replace(",", "").replace(" ", ""))
                    == Decimal(printed_rows[kind][idx]),
                    "numeric spelling differs from rounded private row",
                )
            e["after"] = value
        require(len({e["after"] for e in occ}) == 1, "distinct numeric slot presentations")
        for key in {e["key"] for e in occ}:
            maps = [c[which] for which in ("renderValues", "surfaceValues") if key in c[which]]
            require(bool(maps), "numeric owner missing from render map")
            for values in maps:
                values[key] = occ[0]["after"]
    spec = c["physical"].get("packageCountContext", [])
    for item in spec:
        key = item["owner"]
        if key in owners and owners[key][0] == "quantity":
            item["quantity"] = q[ids[move[owners[key][1]]]]
        item["target_sha256"] = canonical_json_sha256(c["target"])
    return c, {x: q[partner[x]] for x in ids}, move


def replay(cat, row):
    old = row["evidence"]
    src = read_pin(ROOT, old["candidate"])
    path = ROOT / old["candidate"]["path"]
    require(src["documentId"] == row["documentId"], "replacement identity needs additional mapping")
    wording = read_pin(ROOT, old["wording"]) if old.get("wording") else None
    base = cat.render(path, wording_receipt=wording)
    require(
        all(
            base[k] == row[k]
            for k in ("pages", "target", "joinedRawText", "bboxText", "positionedText")
        ),
        "frozen baseline replay differs",
    )
    c, q, move = revised(src, row["target"], row["documentId"])
    raw = (ROOT / cat.entries[row["sourceDocumentId"]]["samplingSource"]["path"]).read_bytes()
    old_edits = src["proof"]["edits"]

    def apply(edits):
        data = bytearray(raw)
        end = len(raw)
        for e in sorted(edits, key=lambda x: x["byteStart"], reverse=True):
            lo, hi = e["byteStart"], e["byteEnd"]
            require(
                hi <= end and raw[lo:hi] == e["before"].encode(), "overlapping/unowned source edits"
            )
            data[lo:hi] = e["after"].encode()
            end = lo
        return bytes(data)

    require(apply(old_edits) == src["joinedRawText"].encode(), "legacy edit list incomplete")
    rewritten = apply(c["proof"]["edits"])
    c["joinedRawText"] = rewritten.decode()
    c["joinedRawTextSha256"] = c["proof"]["renderedSha256"] = sha256_bytes(rewritten)
    directory = WORK / "candidates" / row["documentId"]
    new_path = directory / "candidate.json"
    atomic_publish_json(new_path, c)
    if wording:
        # Wording is reusable only when its entire specified linguistic context and
        # owners are unchanged; do not simply re-sign old wording for a new shipment.
        a = cat.wording_specification(path)
        b = cat.wording_specification(new_path)
        if all(
            re.fullmatch(
                r"(?:signature|signer_[a-z]|onboard_signer|(?:delivery|shipper|consignee|notify)(?:Address|Email|Name|Phone)\d*)",
                key,
                re.I,
            )
            for key in wording["values"]
        ):
            for ctx in (a, b):
                for item in ctx["context"]["printedGoods"]:
                    item.pop("splitGoodsPlacement", None)
        require(
            {k: v for k, v in a.items() if k != "candidateSha256"}
            == {k: v for k, v in b.items() if k != "candidateSha256"},
            "wording context changed",
        )
        wording = {**wording, "candidateSha256": sha256_file(new_path)}
    rendered = cat.render(new_path, wording_receipt=wording)
    expected = copy.deepcopy(row["target"])
    for g in expected["goodsItemDetails"][0]["splitGoodsPlacement"]:
        g["packageQuantity"] = q[g["equipmentIdentifier"]]
    require(rendered["target"] == expected, "non-allocation target changed")
    require(row["pages"] != rendered["pages"], "no printed evidence changed")
    require(len(row["pages"]) == len(rendered["pages"]), "pagination changed")
    delta = []
    for a, b in zip(row["pages"], rendered["pages"], strict=True):
        for x, y in zip(a["regions"], b["regions"], strict=True):
            if x != y:
                require(
                    re.sub(r"\d+", "#", x["text"]) == re.sub(r"\d+", "#", y["text"]),
                    "non-numeric geometry or text change",
                )
                delta.append(
                    {"page": a["index"], "region": x["index"], "from": x["text"], "to": y["text"]}
                )
    require(bool(delta), "no row changes")
    # An unchanged number on a changed line can be legitimate (e.g. 40HC, seal,
    # equipment tare), but not that container's old, distinct cargo mass/cube.
    for old_values in src["physical"]["rows"].values():
        for i, j in enumerate(move):
            if i == j or Decimal(old_values[i]) == Decimal(old_values[j]):
                continue

            def numbers(text):
                return [
                    Decimal(m.replace(",", ""))
                    for m in re.findall(r"(?<![A-Za-z0-9])[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?", text)
                ]

            for change in delta:
                if Decimal(old_values[i]) in numbers(change["from"]):
                    require(
                        Decimal(old_values[i]) not in numbers(change["to"]),
                        "old cargo measure survived a changed row",
                    )
    receipt = {
        "before": old["candidate"],
        "candidate": {"path": str(new_path.relative_to(ROOT)), "sha256": sha256_file(new_path)},
        "permutation": move,
        "orderedPlacement": expected["goodsItemDetails"][0]["splitGoodsPlacement"],
        "regionDiff": delta,
    }
    if wording:
        atomic_publish_json(directory / "wording.json", wording)
    atomic_publish_json(directory / "exchange.json", receipt)
    record = {
        **row,
        **{k: rendered[k] for k in ("pages", "bboxText", "joinedRawText", "positionedText")},
        "target": project_printed_target(expected),
    }
    record.update(text_view_digests(record))
    record["evidence"] = {
        **old,
        "r32AllocationExchange": {
            "path": str((directory / "exchange.json").relative_to(ROOT)),
            "sha256": sha256_file(directory / "exchange.json"),
        },
    }
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--max-accepted", type=int, required=True)
    args = p.parse_args()
    cat = PaddleTemplateCatalog(
        ROOT, json.loads((BASE / "manifest.json").read_bytes())["templateCatalog"]
    )
    findings = []
    pool = defaultdict(list)
    old_shard = (
        ROOT
        / "data/curated/mpci-bl-real600-synthetic7000-country-presentations-r27-positions-v1"
        / "synthetic-train.jsonl"
    )
    with old_shard.open() as original:
        inherited = {json.loads(line)["documentId"] for line in original}
    for line in (BASE / "synthetic-train.jsonl").open():
        r = json.loads(line)
        if r["documentId"] not in inherited:
            continue
        try:
            _, q = quantities(r["target"])
        except ValueError:
            continue
        e = r["target"]["containerInformation"]
        a = r["target"]["goodsItemDetails"][0]["splitGoodsPlacement"]
        if (
            max(q.values()) - min(q.values()) == 1
            and a[0]["packageQuantity"] == max(q.values())
            and len({(v.get("sizeCategory"), v.get("typeCategory")) for v in e}) == 1
        ):
            pool[r["sourceDocumentId"]].append(r)
    accepted = 0
    while any(pool.values()) and accepted < args.max_accepted:
        for sid in sorted(pool):
            if not pool[sid] or accepted == args.max_accepted:
                continue
            r = pool[sid].pop(0)
            try:
                record = replay(cat, r)
                atomic_publish_json(WORK / "replacements" / (r["documentId"] + ".json"), record)
                accepted += 1
                findings.append({"id": r["documentId"], "parent": sid, "status": "replayed"})
            except (ValueError, KeyError) as err:
                findings.append(
                    {"id": r["documentId"], "parent": sid, "status": "held", "reason": str(err)}
                )
    atomic_publish_json(WORK / f"screen-{args.max_accepted}.json", findings)
    print(accepted, Counter(v.get("reason", "pass") for v in findings).most_common(18), flush=True)


if __name__ == "__main__":
    main()
