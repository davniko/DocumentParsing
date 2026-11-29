"""Book R32 slots from native readbacks, with explicit lexical-owner contrasts."""

import argparse
from collections import Counter, defaultdict

from document_ocr.atomic import atomic_publish_json
from scripts.synthesis.r32_pilot import ROOT, WORK, read


def write_plan(name, seed, rows):
    d = WORK / name
    cfg = read(ROOT / "configs/synthesis/mpci_bl_curated_v7_paddle.json")
    matrix = read(WORK / "capability-matrix.json")
    lookup = {s[4:12]: s for s in matrix}
    if len(lookup) != len(matrix):
        raise ValueError("ambiguous short parent identity")
    counts = Counter()
    slots, contrasts, groups = [], {}, defaultdict(list)
    for cohort, shape, prefix, contrast in rows:
        sid = lookup[prefix]
        if matrix[sid]["prerequisite"] != "ready_source":
            raise ValueError("source lacks independent admission")
        counts[sid] += 1
        v = counts[sid]
        n = 2 if shape == "public-groups" else 1
        if n == 2 and set(cfg["declared_packages"]["source_group_counts"].get(sid, [])) == {1}:
            raise ValueError("single-row-only source")
        groups[sid].append(n)
        entry = {"source": sid, "variant": v, "cohort": cohort, "shape": shape}
        if contrast:
            side, key, word, role = contrast
            contrasts[f"{sid}:{v}"] = {"side": side, "key": key, "word": word}
            entry["contrast"] = {**contrasts[f"{sid}:{v}"], "role": role}
        slots.append(entry)
    cfg.update(
        seed=seed,
        source_ids=sorted(counts),
        variants_per_source=max(counts.values()),
        capabilities={s: cfg["capabilities"][s] for s in counts},
        concurrency=8,
        template_sampling={"samples": len(slots), "source_counts": dict(counts)},
        output=str((d / "sampling").relative_to(ROOT)),
        party_boundary_contrasts=contrasts,
    )
    cfg["declared_packages"]["source_group_counts"] = dict(groups)
    atomic_publish_json(d / "slot-assignments.json", slots)
    atomic_publish_json(d / "requested-config.json", cfg)


def supplement():
    # The keys below were read from original wording receipts AND matched to
    # their actual shared native spans. New draws must re-prove final ownership.
    rows = []
    for prefix, key, side, word, role in [
        ("2c30f72b", "name_7", "name_end", "HOUSE", "consignee"),
        ("bbbb29ef", "v004", "address_start", "HOUSE", "consignee"),
        ("e827ecdd", "v001", "name_end", "EXPORT", "consignee"),
        ("49feedab", "lexical_00", "address_start", "EXPORT", "consignee"),
        ("dd69725e", "postal_0", "address_start", "PORT", "shipper"),
        ("630cd159", "recipient_name", "name_end", "TRADING", "consignee"),
        ("0ad3c6b5", "v014", "address_start", "TRADING", "consignee"),
        ("9d4a6b90", "v004", "address_start", "CENTRE", "consignee"),
        ("b8544221", "v003", "name_end", "CENTRE", "consignee"),
        ("f1f044b2", "postal_2", "address_start", "PARK", "consignee"),
        ("9d4a6b90", "v003", "name_end", "EXPORT", "consignee"),
        ("2c30f72b", "postal_2", "address_start", "EXPORT", "consignee"),
    ]:
        rows.append(
            ("boundary", "opposite-ownership", prefix, (side, key, word, "/parties/" + role))
        )
    for cohort, shape, parents in [
        ("inventory", "short-unsealed", ["c06401a6", "92bc5451"]),
        ("inventory", "longer-sealed-control", ["48973902", "5718f96f", "4fc21678"]),
        ("allocation", "membership-only", ["69209200", "3dc8551d", "7f8fafe7", "69209200"]),
        ("allocation", "complete", ["68748b4d", "fce1bfea"]),
        ("mixed", "public-groups", ["654e017c", "20373d1e", "383ed9b9", "1dd210b4"]),
    ]:
        rows.extend((cohort, shape, p, None) for p in parents)
    write_plan("pilot-supplement", 2026112831, rows)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    supplement()
