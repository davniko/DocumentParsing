"""Global constraints for conditional, unruled allocation envelopes."""

from __future__ import annotations

from itertools import combinations

import numpy as np

from scripts.r38_supervision import development, extents
from scripts.r38_supervision.store import check, encode, sha

from .ink_layout import SIDES


def bind(page, proposal, image, report):
    # scope.Inventory.guard remains responsible for authorization, including
    # linkage restrictions outside of the page-local split binding.
    group = proposal["split_binding"]
    lane = group["disposition"]
    cohorts = {
        "development": (*development.ORDER, "extension", "comparison", "exposed"),
        "boundary_review": ("known_form",),
        "sparse_review": ("sparse_review",),
    }
    check(
        lane in cohorts
        and proposal["stratum"] in cohorts[lane]
        and group["development_eligible"] is (lane == "development")
        and group["training_approved"] is report["training_approved"] is False
        and (group["sha256"], group["page_index"])
        == (page["source_sha256"], page["source_page_index"])
        and all(group[k] == page[k] for k in ("split", "use", "role"))
        and page["split"] in ("train", "expansion")
        and page["use"] == "bill",
        "Outside bill geometry scope",
    )
    check(
        image.dtype == np.uint8
        and image.shape == (*reversed(page["deskew_wh"]), 3)
        and sha(memoryview(np.ascontiguousarray(image))) == report["deskewed_bgr_sha256"]
        and report["proposal_sha256"]
        == proposal["proposal_sha256"]
        == sha(encode({k: v for k, v in proposal.items() if k != "proposal_sha256"}))
        and extents.audit(page, proposal) == proposal["extent_audit"],
        "Detached geometry evidence",
    )


def available(region, side):
    edge = region["edge_details"][side]
    return (
        region["orientation"] == "horizontal"
        and region["region_kind"] not in (None, "margin_sidebar")
        and region["semantic_role"] not in (None, "margin_sidebar")
        and bool(region["ownership_confidence_mask"])
        and all(v == "proposed" for v in region["ownership_confidence_mask"].values())
        and region["vlm_borders"][side] is False
        and region["borders"][side] == "none"
        and edge["status"] == "no_supported_rule"
        and "vector_conflict" not in edge
    )


def intersects(rects, box):
    return (np.minimum(rects[:, 2:], box[2:]) > np.maximum(rects[:, :2], box[:2])).all(axis=1)


def _overlaps(rects):
    # Test every pair including small overlaps and sidebars. An area decrease
    # can still be a regression in normalized intersection when a cell shrinks.
    i, j = np.triu_indices(len(rects), 1)
    size = rects[:, 2:] - rects[:, :2]
    area = size.prod(axis=1)
    lengths = np.minimum(rects[i, 2:], rects[j, 2:]) - np.maximum(rects[i, :2], rects[j, :2])
    overlap = np.maximum(lengths, 0).prod(axis=1)
    return np.column_stack(
        (overlap, overlap / np.minimum(area[i], area[j]), overlap / (area[i] + area[j] - overlap))
    )


class Baseline:
    """Retain the entire starting page for simultaneous, all-pairs verification."""

    def __init__(self, page, proposal):
        self.extent = np.tile(page["deskew_wh"], 2)
        self.regions = proposal["regions"]
        self.rects = np.asarray(
            [
                [
                    r["edge_details"][side]["canonical_px"]
                    if r["edge_details"][side]["status"] == "observed"
                    else r["box_norm_raw_vlm"][i] * self.extent[i]
                    for i, side in enumerate(SIDES)
                ]
                for r in self.regions
            ],
            dtype=float,
        )
        self.index = {r["id"]: i for i, r in enumerate(self.regions)}
        self.own = []
        for region in self.regions:
            own = sorted(
                idx
                for kind in ("static", "clerk", "mixed", "unresolved")
                for idx in region[kind + "_line_ids"]
            )
            check(
                set(map(str, own)) == region["ownership_confidence_mask"].keys(),
                "Detached allocation ownership",
            )
            self.own.append(own)
        self.ids = np.asarray([idx for group in self.own for idx in group])
        self.owners = np.repeat(np.arange(len(self.own)), list(map(len, self.own)))
        self.boxes, self.poly, self.centers = extents._geometry(page)
        self.before = self.spills(self.rects)
        for key, audit in (
            ("strict_spills", "pixel_audit"),
            ("polygon_spills", "extent_audit"),
            ("polygon_center_outside", "extent_audit"),
        ):
            check(
                self.before[key] == sorted(proposal[audit][key]), "Cannot reproduce original spills"
            )
        self.overlaps = _overlaps(self.rects)

    def spills(self, rects):
        bounds = rects[self.owners]

        def outside(boxes):
            return sorted(
                self.ids[np.any((bounds - boxes[self.ids]) * (1, 1, -1, -1) > 0, axis=1)].tolist()
            )

        return dict(
            strict_spills=outside(self.boxes),
            polygon_spills=outside(self.poly),
            polygon_center_outside=outside(self.centers),
        )

    def _order(self, rects):
        return sorted(
            range(len(rects)),
            key=lambda i: (
                rects[i, 1],
                rects[i, 0],
                rects[i, 3],
                rects[i, 2],
                self.regions[i]["reader_id"],
            ),
        )

    def guard(self, rects):
        if not (
            (rects[:, 2:] > rects[:, :2]).all()
            and (rects >= 0).all()
            and (rects <= self.extent).all()
        ):
            return "invalid_geometry"
        if (_overlaps(rects) > self.overlaps).any():
            return "pair_intersection_increased"
        if any(not set(items) <= set(self.before[k]) for k, items in self.spills(rects).items()):
            return "new_spill"
        # Keep the canonical region ordering stable even when two rows
        # have tied leading coordinates and only their lower edges differ.
        if self._order(rects) != self._order(self.rects):
            return "canonical_order_changed"
        for i, j in zip(*np.nonzero(rects != self.rects), strict=True):
            check(available(self.regions[i], SIDES[j]), "Protected edge moved")
            near = np.asarray(self.own[i], dtype=int)
            sign = 1 if j >= 2 else -1
            if (self.boxes[near, j] * sign > rects[i, j] * sign).any():
                return "native_extent_conflict"
        return None

    def summary(self, rects):
        rows = self.spills(rects)
        rows["overlap_pairs"] = []
        rows["substantial_overlap_pairs"] = []
        for (a, b), scores in zip(combinations(self.regions, 2), _overlaps(rects), strict=True):
            if scores[0] <= 0:
                continue
            pair = [a["id"], b["id"]]
            rows["overlap_pairs"].append(pair)
            if scores[1] > 0.05 and all(
                r[k] != "margin_sidebar" for r in (a, b) for k in ("region_kind", "semantic_role")
            ):
                rows["substantial_overlap_pairs"].append(pair)
        return rows
