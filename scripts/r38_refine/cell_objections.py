"""Narrow permissions for authenticated dissent after a cell clarification.

A structural dispute participates in normal component closure. A conflicting
type or print observation only removes that observation, except where a
specific component proof requires the type. The original measurements remain
intact and are never replaced with the earlier reader's answer.
"""

from scripts.r38_supervision.store import check

from . import masks

BLOCK = "rejected_cell_conflict"
SCOPE = "rejected_cell_page_scope"


def conflicts(row):
    history = row.get("cell_history")
    if history is None:
        return None
    fields = history["withheld_fields"]
    blocked = history["blocked_regions"]
    tracks = history["blocked_tracks"]
    check(
        history["proposal_sha256"] == row["proposal_sha256"]
        and history["training_approved"] is False
        and history["attempts"]
        and set(tracks) <= set(masks.TABLES)
        and fields.keys().isdisjoint(blocked)
        and (fields.keys() | set(blocked)) <= row["screen"]["boxes"].keys()
        and all(set(names) <= masks.REGION.keys() for names in fields.values()),
        "Detached negative cell evidence",
    )
    if (
        fields
        or blocked
        or tracks
        or history["withhold_page_role"]
        or history["page_role_conflict"]
    ):
        return history
    return None


def mask_fields(row, data):
    history = conflicts(row)
    if history:
        for rid, names in history["withheld_fields"].items():
            token = data["regions"][data["region_order"].index(rid)]
            for name in names:
                token["values"][name] = None
                token["mask"][name] = False
            # A zero count and zero height are one joint absence assertion.
            if "caption_h_norm" in names and token["values"]["n_static_lines_bucket"] == "0":
                token["values"]["n_static_lines_bucket"] = None
                token["mask"]["n_static_lines_bucket"] = False


def verify(row, data, *, auxiliary=None):
    """Recheck the target after every stage, including all added binary signals."""
    history = conflicts(row)
    if not history:
        return
    check(
        not history["page_role_conflict"]
        and not (history["withhold_page_role"] and data["conditioning"]["mask"]["page_role"]),
        "Disputed historical page function",
    )
    for rid in history["blocked_regions"]:
        token = data["regions"][data["region_order"].index(rid)]
        check(not any(token["mask"].values()), "Prior cell veto bypassed")
        if auxiliary is not None:
            check(
                rid not in auxiliary["bounds"]
                and rid not in auxiliary["drawn"]
                and all(v is None for v in auxiliary["border_present"][rid].values()),
                "Prior cell veto bypassed by auxiliary targets",
            )
    for rid, fields in history["withheld_fields"].items():
        token = data["regions"][data["region_order"].index(rid)]
        check(not any(token["mask"][k] for k in fields), "Disputed field reactivated")
    for name in history["blocked_tracks"]:
        check(
            not any(any(t["mask"].values()) for t in data["tables"][name])
            and (name != "freight" or not data["conditioning"]["mask"]["has_freight_table"]),
            "Disputed cell track reactivated",
        )
        if auxiliary is not None:
            check(
                all(v is None for t in auxiliary["divider_present"][name] for v in t.values()),
                "Disputed cell divider reactivated",
            )
