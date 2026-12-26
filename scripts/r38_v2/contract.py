"""Model-facing V2 shape. Region order indexes proposals and never proves occupancy."""

from scripts.r38_refine import masks
from scripts.r38_supervision.store import check

ROLE_FAMILY = {
    **dict.fromkeys(("legal_prose", "legal_col_1", "legal_col_2", "legal_col_3"), "legal"),
    **dict.fromkeys(("notify", "also_notify"), "notification"),
    **dict.fromkeys(("vessel_voyage", "vessel_only", "voyage_only"), "transport"),
    **dict.fromkeys(("issue_place_date", "place_of_issue", "date_of_issue"), "issue"),
    **dict.fromkeys(("port_discharge", "place_delivery", "final_dest"), "destination"),
    **dict.fromkeys(("place_receipt", "port_loading"), "origin"),
    **dict.fromkeys(
        ("booking_ref", "export_refs", "service_contract", "consignee_ref", "other_ref_box"),
        "reference",
    ),
}
KIND_FAMILY = dict.fromkeys(("party_box", "ref_box", "route_box", "execution_box"), "field_box")
INDEX_FIELDS = (
    "sha256",
    "page_index",
    "logical_index",
    "pdf_id",
    "split",
    "annotation_lane",
    "split_group_id",
    "isolation_group_id",
    "prior_reader_block",
    "benchmark24_block",
    "proposal_sha256",
)


PROTOCOL = "r38_conditional_layout_v2"
CONTROL = {k: masks.CONDITION[k] for k in ("page_role", "form_style", "has_freight_table")}
PAGE = {"aspect_ratio": "positive"}
COLUMN = dict(used=bool, x_start="unit", header=bool, body=bool)
TABLES = ("cargo", "freight")
PLACEMENT = {
    "top_left": "above",
    "top_center": "above",
    "inline_left": "beside",
    "full_cell_prose": "full_panel",
    "rotated_sidebar": "rotated_sidebar",
    "none": "none",
}
INHERITED = (
    *masks.XY,
    "region_kind",
    "semantic_role",
    "orientation",
    "static_chrome_kind",
    "n_static_lines_bucket",
    "caption_h_norm",
)
BORDERS = tuple("border_" + side for side in masks.SIDES)
REGION = {
    **{k: masks.REGION[k] for k in INHERITED},
    "semantic_role": masks.REGION["semantic_role"] - {"[EMPTY]"},
    # The source used freight_table for both single fields and multi-column
    # areas. Keep the unresolved class distinct from verified monetary grids.
    "region_kind": masks.REGION["region_kind"]
    | {"freight_panel", "freight_list", "freight_unspecified"},
    "caption_placement": set(PLACEMENT.values()),
    "role_family": set(ROLE_FAMILY.values()),
    "kind_family": set(KIND_FAMILY.values()),
    "print_present": bool,
    **dict.fromkeys(BORDERS, bool),
}
FAMILIES = (
    ("semantic_role", "role_family", ROLE_FAMILY),
    ("region_kind", "kind_family", KIND_FAMILY),
)
DENIED = (
    "inventory_approved",
    "training_approved",
    "unmasked_training_approved",
    "joint_conditioning_approved",
    "packet_inheritance_approved",
    "text_reuse_approved",
    "clerk_approved",
    "transfer_approved",
)
TYPES = frozenset(("semantic_role", "region_kind"))
DERIVED = frozenset(("role_family", "kind_family"))
ALLOCATION_FIELDS = TYPES.union(masks.XY)


def _track(cols):
    check(len(cols) == masks.TRACK_COUNT, "Wrong column capacity")
    prior = True
    last_x = None
    for i, col in enumerate(cols):
        v = masks._require(col, COLUMN)
        used, x = v["used"], v["x_start"]
        check(prior is True or prior is used, "Column beyond end or unsupported suffix")
        if used is not True:
            check(x is None, "Inactive column carries a position")
        if used is not True or i == 0:
            check(v["header"] is v["body"] is None, "Unattached divider")
        if x is not None:
            check(last_x is None or x > last_x, "Crossed column starts")
            last_x = x
        prior = used


def _region(slot, limits):
    v = masks._require(slot, REGION)
    for child, parent, lookup in FAMILIES:
        if v[child] is not None:
            check(v[parent] == lookup.get(v[child]), "Parent contradicts fine type")
    for x, side in zip(masks.XY, BORDERS, strict=True):
        check(v[side] is None or v[x] is not None, "Detached border")
        if x in limits:
            masks._field(x, limits[x], "unit")
            check(v[x] is None and limits[x] is not None, "Unretired bound")
    for a, b in (("x1", "x2"), ("y1", "y2")):
        check(v[a] is None or v[b] is None or v[a] < v[b], "Collapsed region")
    kind, present = v["static_chrome_kind"], v["print_present"]
    check(kind is None or present is (kind != "none"), "Detached print flag")
    bucket, height = v["n_static_lines_bucket"], v["caption_h_norm"]
    if present is not None and bucket is not None:
        check(present is (bucket != "0"), "Print count conflict")
    if height is not None or bucket == "0":
        check(
            bucket is not None
            and (height == 0) == (bucket == "0")
            and (height == 0 or v["orientation"] is not None),
            "Detached print height",
        )
    return {k for k, seen in slot["mask"].items() if seen}


def validate(targets, scope):
    check(
        targets.keys() == {"regions", "region_order", "bounds", "tables", "conditioning", "page"},
        "Unexpected target shape",
    )
    check(scope in {"conditional", "localized", "types_only", "allocations"}, "Unknown permission")
    order, bounds = targets["region_order"], targets["bounds"]
    check(
        0 < len(order) <= masks.REGION_COUNT
        and len(set(order)) == len(order)
        and all(rid in _VALID_IDS for rid in order)
        and len(order) == len(targets["regions"]),
        "Bad region index",
    )
    check(
        bounds.keys() <= set(order)
        and all(b and b.keys() <= set(masks.XY) for b in bounds.values()),
        "Bad bound",
    )
    masks._require(targets["page"], PAGE)
    masks._require(targets["conditioning"], CONTROL)
    check(targets["tables"].keys() == set(TABLES), "Wrong table set")
    for track in targets["tables"].values():
        _track(track)
    global_tokens = [
        targets["page"],
        targets["conditioning"],
        *(t for track in targets["tables"].values() for t in track),
    ]
    any_global = any(any(t["mask"].values()) for t in global_tokens)
    if scope != "conditional":
        check(not any_global and not bounds, "Local evidence widened to page")
    active = False
    allocated = False
    for rid, slot in zip(order, targets["regions"], strict=True):
        fields = _region(slot, bounds.get(rid, {}))
        active |= bool(fields)
        if scope == "types_only":
            check(fields - DERIVED == TYPES, "Held cover exceeded type-only permission")
        if scope == "allocations":
            supplied = fields - DERIVED
            check(supplied in (TYPES, ALLOCATION_FIELDS), "Incomplete or excessive allocation")
            allocated |= supplied == ALLOCATION_FIELDS
        if scope == "localized" and fields:
            check(fields - DERIVED == ALLOCATION_FIELDS, "Local scope widened")
    check(scope != "allocations" or allocated, "Allocation scope requires a placed region")
    check(active or any_global, "Empty supervision record")


_VALID_IDS = {f"R{n:02}" for n in range(1, masks.REGION_COUNT + 1)}
