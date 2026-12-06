"""Pre-indexed hybrid template pool for fast, controllable Zone-Mix & Quadrant-Mix synthesis.

Pre-computes geometric, typographic, brand, corridor, negotiability, container-bucket, and
page-bucket compatibility descriptors once per template across BOTH:
  - multi-descendant audited synthetic templates (e.g., 341 clean-seam / 233 quadrant-clean), AND
  - already-labeled un-templatized real-train B/Ls (e.g., 151 additional clean-seam 1-shot donors).

Pre-filtering compatible pairs/triples in-memory before stitching cuts Quadrant-Mix latency by
~5-10x while letting callers explicitly dial container-count distributions (`0_ctr`, `1_ctr`,
`2_4_ctr`, `5plus_ctr`), page counts (`1_page`, `2_page`, `3plus_page`), finer-detail tags
(`blank_seal`, `dg`, `reefer`, `to_order`, `notify_same_as`), and `descendants_per_template`.
"""

from __future__ import annotations

import json
import random
import re
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from document_ocr.spatial_inputs.paddle import pages_from_record
from document_ocr.spatial_inputs.paddle_layout_jitter import PaddleLayoutJitterPolicy
from document_ocr.synthesis.direct_layout.ocr_noise import PaddleOcrBoxNoisePolicy
from document_ocr.synthesis.direct_layout.quadrant_mix import (
    QuadrantMixConfig,
    _party_quadrant,
    _split_upper_quadrants,
    find_clean_quadrant,
    generate_quadrant_mix_sample,
)
from document_ocr.synthesis.direct_layout.zone_mix import (
    _EGYPT_CORRIDOR_RE,
    _UPPER_ORIG_BOX_RE,
    _WAYBILL_BANNER_RE,
    ZoneMixConfig,
    _check_party_side,
    _detect_brands,
    _horizontal_frame,
    _median_box_height_norm,
    _norm_alnum,
    _upper_destination_corridor,
    find_clean_seam,
    generate_zone_mix_sample,
)

ContainerBucket = Literal["0_ctr", "1_ctr", "2_4_ctr", "5plus_ctr"]
PageBucket = Literal["1_page", "2_page", "3plus_page"]
MixMode = Literal["zone_mix", "quadrant_mix", "boutique_elastic"]
CarrierTierName = Literal["major_liner", "regional_liner", "forwarder_hbl"]

MAJOR_LINER_BRANDS: frozenset[str] = frozenset(
    {
        "MAERSK",
        "MSC",
        "CMA_CGM",
        "HAPAG_LLOYD",
        "COSCO",
        "OOCL",
        "ONE",
        "EVERGREEN",
        "YANG_MING",
        "HMM",
        "ZIM",
        "WAN_HAI",
        "PIL",
    }
)
REGIONAL_LINER_BRANDS: frozenset[str] = frozenset(
    {
        "EMIRATES_SHIPPING",
        "SEA_LEAD",
        "ARKAS",
        "TURKON",
        "GRIMALDI",
        "MESSINA",
        "TARROS",
        "KMTC",
        "SINOKOR",
        "SITC",
        "RCL",
        "TS_LINES",
        "SAFEEN",
        "BORCHARD",
        "CU_LINES",
    }
)


def classify_carrier_tier(brands: frozenset[str]) -> tuple[str, CarrierTierName]:
    """Return `(primary_brand_key, carrier_tier)` matching MacroLayoutBlueprint.condition."""
    if not brands:
        return "NON_MAJOR_FWD", "forwarder_hbl"
    major = sorted(brands & MAJOR_LINER_BRANDS)
    if major:
        return major[0], "major_liner"
    regional = sorted(brands & REGIONAL_LINER_BRANDS)
    if regional:
        return regional[0], "regional_liner"
    return sorted(brands)[0], "forwarder_hbl"

_TO_ORDER_RE = re.compile(r"TO\s+(?:THE\s+)?ORDER", re.I)
_MARKS_RE = re.compile(r"MARKS\s*(?:&|AND)\s*N|N/M\b|AS\s+ADDRESSED|LOT\s*NO", re.I)
_VAT_RE = re.compile(r"\b(?:VAT|TAX\s*ID|EORI|TIN|CRN|ACID|NTN|GST|P\.IVA)\b", re.I)
_LBS_RE = re.compile(r"\b(?:LBS?|POUNDS?)\b")
_EU_DEC_RE = re.compile(r"\b\d{1,3}\.\d{3},\d{2,3}\b")


def _unwrap_target(rec: Mapping[str, Any]) -> dict[str, Any]:
    target = rec["target"]
    if "documentPatch" in target:
        return dict(target["documentPatch"])
    return dict(target)


def _container_bucket(target: Mapping[str, Any]) -> ContainerBucket:
    n_ctrs = len(target.get("containerInformation") or [])
    if n_ctrs == 0:
        return "0_ctr"
    if n_ctrs == 1:
        return "1_ctr"
    if n_ctrs <= 4:
        return "2_4_ctr"
    return "5plus_ctr"


def _page_bucket(rec: Mapping[str, Any]) -> PageBucket:
    n_pages = len(rec.get("pages") or [])
    if n_pages <= 1:
        return "1_page"
    if n_pages == 2:
        return "2_page"
    return "3plus_page"


def _extract_tags(rec: Mapping[str, Any]) -> frozenset[str]:
    tags: set[str] = set()
    t = _unwrap_target(rec)
    txt = str(rec.get("joinedRawText") or "")
    if not txt:
        txt = " ".join(
            str(r.get("text") or "") for p in rec.get("pages") or [] for r in p.get("regions") or []
        )
    if t.get("negotiability") == "negotiable":
        tags.add("negotiable")
    if _TO_ORDER_RE.search(txt[:1800]):
        tags.add("to_order")
    parties = t.get("parties") or {}
    nps = parties.get("notifyParties") or []
    if any(isinstance(x, dict) and x.get("sameAs") for x in nps):
        tags.add("notify_same_as")
    if len(nps) >= 2:
        tags.add("multi_notify")
    if parties.get("deliveryAgent"):
        tags.add("has_delivery_agent")
    if _VAT_RE.search(txt):
        tags.add("has_vat_or_acid")
    if _MARKS_RE.search(txt):
        tags.add("has_marks")
    ctrs = t.get("containerInformation") or []
    if any(not c.get("sealNumbers") for c in ctrs):
        tags.add("blank_seal")
    goods = t.get("goodsItemDetails") or []
    if any(g.get("dangerousGoods") for g in goods):
        tags.add("dg")
    if (
        any(g.get("temperature") or g.get("reeferTemperature") for g in goods)
        or "REEFER" in txt.upper()
    ):
        tags.add("reefer")
    if _LBS_RE.search(txt):
        tags.add("lbs_unit")
    if _EU_DEC_RE.search(txt):
        tags.add("eu_comma_dec")
    return frozenset(tags)


@dataclass(frozen=True)
class DonorTemplateEntry:
    """Pre-indexed structural & semantic summary for one reusable donor template."""

    template_id: str
    source_kind: Literal["synthetic_template", "real_oneshot"]
    records: tuple[dict[str, Any], ...]
    seam_y: float
    has_clean_quadrant: bool
    negotiability: str
    upper_corridor: str
    lower_has_egypt: bool
    upper_brands: frozenset[str]
    lower_brands: frozenset[str]
    right_brands: frozenset[str]
    left_brands: frozenset[str]
    upper_h: float
    lower_h: float
    right_h: float
    upper_span_x: float
    lower_span_x: float
    upper_max_y: float
    lower_span_y: float
    container_bucket: ContainerBucket
    page_bucket: PageBucket
    tags: frozenset[str]
    upper_a_eligible: bool = True
    quad_a_eligible: bool = False
    lower_c_eligible: bool = True
    number_of_originals: int | None = None
    upper_has_waybill_banner: bool = False
    upper_has_explicit_orig_box: bool = False
    carrier_brand: str = "NON_MAJOR_FWD"
    carrier_tier: CarrierTierName = "forwarder_hbl"


def _transport_grounded_in_text(target: Mapping[str, Any], text: str) -> bool:
    """Return True if all present transport fields (`vesselName`, `voyageNumber`, `vesselImoNumber`)
    with >= 3 alphanumeric chars appear in `text`."""
    transport = target.get("transport")
    if not isinstance(transport, Mapping):
        return True
    haystack = _norm_alnum(text)
    for key in ("vesselName", "voyageNumber", "vesselImoNumber"):
        val = transport.get(key)
        if val is None:
            continue
        needle = _norm_alnum(str(val))
        if len(needle) >= 3 and needle not in haystack:
            return False
    return True


def _index_template(
    template_id: str,
    source_kind: Literal["synthetic_template", "real_oneshot"],
    records: list[dict[str, Any]],
    *,
    zone_cfg: ZoneMixConfig,
    quad_cfg: QuadrantMixConfig,
) -> DonorTemplateEntry | None:
    seam_ok: list[tuple[dict[str, Any], float]] = []
    for rec in records:
        s = find_clean_seam(rec, config=zone_cfg)
        if s is not None:
            seam_ok.append((rec, s))
    if not seam_ok:
        return None

    rep, seam_y = seam_ok[0]
    pages = pages_from_record(rep)
    pw, ph = float(pages[0].width), float(pages[0].height)
    upper_regs = [r for r in pages[0].regions if (r.box[1] + r.box[3]) * 0.5 / ph < seam_y]
    lower_regs = [r for r in pages[0].regions if (r.box[1] + r.box[3]) * 0.5 / ph >= seam_y]
    if len(upper_regs) < 10 or len(lower_regs) < 10:
        return None

    t = _unwrap_target(rep)
    vessel = str((t.get("transport") or {}).get("vesselName") or "")
    u_blob = " ".join(r.text for r in upper_regs)
    l_blob = (
        " ".join(r.text for r in lower_regs)
        + " "
        + " ".join(r.text for p in pages[1:] for r in p.regions)
    )
    u_brands = frozenset(_detect_brands(u_blob, exclude_vessel=vessel))
    l_brands = frozenset(_detect_brands(l_blob, exclude_vessel=vessel))

    u_x1, u_x2 = _horizontal_frame(upper_regs, pw)
    l_x1, l_x2 = _horizontal_frame(lower_regs, pw)
    u_h = _median_box_height_norm(upper_regs, ph)
    l_h = _median_box_height_norm(lower_regs, ph)
    u_max_y = max(r.box[3] / ph for r in upper_regs)
    l_span_y = max(
        max(r.box[3] / ph for r in lower_regs) - min(r.box[1] / ph for r in lower_regs),
        0.05,
    )

    quad_geom = find_clean_quadrant(rep, config=quad_cfg)
    has_quad = quad_geom is not None
    r_brands = u_brands
    lf_brands = u_brands
    r_h = u_h
    upper_a_eligible = _transport_grounded_in_text(t, u_blob) and all(
        _check_party_side(rep, role, seam_y) != "ambiguous"
        for role in ("deliveryAgent", "forwardingAgent")
    )
    quad_a_eligible = False
    if quad_geom is not None:
        banner, left_a, right_b, route_a = _split_upper_quadrants(pages[0], quad_geom)
        if len(left_a) >= 5 and len(right_b) >= 3 and len(route_a) >= 3:
            left_route_blob = " ".join(r.text for r in left_a + route_a)
            r_brands = frozenset(
                _detect_brands(" ".join(r.text for r in banner + right_b), exclude_vessel=vessel)
            )
            lf_brands = frozenset(_detect_brands(left_route_blob, exclude_vessel=vessel))
            r_h = _median_box_height_norm(right_b, ph)
            quad_a_eligible = _transport_grounded_in_text(t, left_route_blob) and all(
                _party_quadrant(rep, role, quad_geom) not in ("upper_right", "ambiguous")
                for role in ("deliveryAgent", "forwardingAgent")
            )
        else:
            has_quad = False

    # Keep union of tags across descendants so rare tags are discoverable.
    all_tags: set[str] = set()
    for rec, _ in seam_ok:
        all_tags.update(_extract_tags(rec))

    primary_brand, tier_name = classify_carrier_tier(u_brands | l_brands)

    return DonorTemplateEntry(
        template_id=template_id,
        source_kind=source_kind,
        records=tuple(r for r, _ in seam_ok),
        seam_y=seam_y,
        has_clean_quadrant=has_quad,
        negotiability=str(t.get("negotiability") or ""),
        upper_corridor=_upper_destination_corridor(t),
        lower_has_egypt=bool(_EGYPT_CORRIDOR_RE.search(l_blob)),
        upper_brands=u_brands,
        lower_brands=l_brands,
        right_brands=r_brands,
        left_brands=lf_brands,
        upper_h=u_h,
        lower_h=l_h,
        right_h=r_h,
        upper_span_x=max(u_x2 - u_x1, 0.30),
        lower_span_x=max(l_x2 - l_x1, 0.30),
        upper_max_y=u_max_y,
        lower_span_y=l_span_y,
        container_bucket=_container_bucket(t),
        page_bucket=_page_bucket(rep),
        tags=frozenset(all_tags),
        upper_a_eligible=upper_a_eligible,
        quad_a_eligible=quad_a_eligible,
        number_of_originals=(
            int(t["numberOfOriginals"])
            if isinstance(t.get("numberOfOriginals"), int)
            and not isinstance(t.get("numberOfOriginals"), bool)
            else None
        ),
        upper_has_waybill_banner=bool(_WAYBILL_BANNER_RE.search(u_blob)),
        upper_has_explicit_orig_box=bool(_UPPER_ORIG_BOX_RE.search(u_blob)),
        carrier_brand=primary_brand,
        carrier_tier=tier_name,
    )


def _brands_compatible(*brand_sets: frozenset[str]) -> bool:
    non_empty = [bs for bs in brand_sets if bs]
    if len(non_empty) < 2:
        return True
    return bool(set.intersection(*(set(bs) for bs in non_empty)))


class HybridTemplatePool:
    """Stateful pre-indexed pool supporting fast, controllable Zone-Mix & Quadrant-Mix sampling."""

    def __init__(
        self,
        entries: Sequence[DonorTemplateEntry],
        *,
        zone_config: ZoneMixConfig | None = None,
        quadrant_config: QuadrantMixConfig | None = None,
    ) -> None:
        if len(entries) < 2:
            raise ValueError("HybridTemplatePool requires at least 2 clean-seam donor templates")
        self.zone_config = zone_config or ZoneMixConfig()
        self.quadrant_config = quadrant_config or QuadrantMixConfig()
        self.elastic_config = self.quadrant_config.model_copy(
            update={"enable_boutique_elastic": True}
        )
        self.entries: tuple[DonorTemplateEntry, ...] = tuple(entries)
        self.quad_entries: tuple[DonorTemplateEntry, ...] = tuple(
            e for e in entries if e.has_clean_quadrant
        )
        self._by_id: dict[str, DonorTemplateEntry] = {e.template_id: e for e in entries}

        # Pre-compute Zone-Mix lower adjacency and Quadrant-Mix right adjacency.
        self._zm_lowers: dict[str, tuple[DonorTemplateEntry, ...]] = {}
        self._qm_rights: dict[str, tuple[DonorTemplateEntry, ...]] = {}
        for u in self.entries:
            self._zm_lowers[u.template_id] = tuple(
                lo for lo in self.entries if self._is_zm_pair_compatible(u, lo)
            )
        for lf in self.quad_entries:
            self._qm_rights[lf.template_id] = tuple(
                rt for rt in self.quad_entries if self._is_qm_upper_compatible(lf, rt)
            )

    def _is_zm_pair_compatible(self, u: DonorTemplateEntry, lo: DonorTemplateEntry) -> bool:
        if u.template_id == lo.template_id:
            return False
        cfg = self.zone_config
        ratio_h = lo.lower_h / max(u.upper_h, 1e-4)
        if not (cfg.min_font_height_ratio <= ratio_h <= cfg.max_font_height_ratio):
            return False
        if abs((u.upper_span_x / lo.lower_span_x) - 1.0) > cfg.max_margin_scale_delta:
            return False
        avail = 0.985 - (u.upper_max_y + cfg.seam_gap_frac)
        if avail < lo.lower_span_y * cfg.min_y_scale_lower:
            return False
        if cfg.enforce_carrier_coherence and not _brands_compatible(
            u.upper_brands, lo.lower_brands
        ):
            return False
        return not (
            cfg.enforce_corridor_coherence and lo.lower_has_egypt and u.upper_corridor != "egypt"
        )

    def _is_qm_upper_compatible(self, lf: DonorTemplateEntry, rt: DonorTemplateEntry) -> bool:
        if lf.template_id == rt.template_id:
            return False
        cfg = self.quadrant_config
        if cfg.enforce_negotiability_coherence and lf.negotiability != rt.negotiability:
            return False
        ratio_h = rt.right_h / max(lf.upper_h, 1e-4)
        if not (cfg.min_font_height_ratio <= ratio_h <= cfg.max_font_height_ratio):
            return False
        return not (
            cfg.enforce_carrier_coherence
            and not _brands_compatible(lf.left_brands, rt.right_brands)
        )

    @classmethod
    def from_records(
        cls,
        *,
        synthetic_by_template: Mapping[str, list[dict[str, Any]]],
        real_oneshot_records: Sequence[dict[str, Any]] = (),
        zone_config: ZoneMixConfig | None = None,
        quadrant_config: QuadrantMixConfig | None = None,
    ) -> HybridTemplatePool:
        """Build a pre-indexed pool from grouped synthetic templates + un-templatized real docs."""

        z_cfg = zone_config or ZoneMixConfig()
        q_cfg = quadrant_config or QuadrantMixConfig()
        entries: list[DonorTemplateEntry] = []
        seen_ids: set[str] = set()

        for tid, recs in sorted(synthetic_by_template.items()):
            entry = _index_template(tid, "synthetic_template", recs, zone_cfg=z_cfg, quad_cfg=q_cfg)
            if entry is not None:
                entries.append(entry)
                seen_ids.add(tid)

        for rec in real_oneshot_records:
            did = str(rec.get("documentId") or "")
            if not did or did in seen_ids:
                continue
            entry = _index_template(did, "real_oneshot", [rec], zone_cfg=z_cfg, quad_cfg=q_cfg)
            if entry is not None:
                entries.append(entry)
                seen_ids.add(did)

        return cls(entries, zone_config=z_cfg, quadrant_config=q_cfg)

    @classmethod
    def from_jsonl_sources(
        cls,
        *,
        synthetic_paths: Sequence[Path],
        real_train_path: Path | None = None,
        max_descendants_per_template: int = 12,
        exclude_template_ids: set[str] | None = None,
        zone_config: ZoneMixConfig | None = None,
        quadrant_config: QuadrantMixConfig | None = None,
    ) -> HybridTemplatePool:
        """Load and index pre-jitter synthetic JSONLs plus optional un-templatized real-train."""

        excluded = exclude_template_ids or set()
        by_tpl: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for path in synthetic_paths:
            with path.open(encoding="utf-8") as fh:
                for line in fh:
                    rec = json.loads(line)
                    sid = str(rec.get("sourceDocumentId") or rec.get("documentId") or "")
                    if not sid or sid in excluded:
                        continue
                    if len(by_tpl[sid]) < max_descendants_per_template:
                        by_tpl[sid].append(rec)

        real_oneshots: list[dict[str, Any]] = []
        if real_train_path is not None and real_train_path.exists():
            with real_train_path.open(encoding="utf-8") as fh:
                for line in fh:
                    rec = json.loads(line)
                    did = str(rec.get("documentId") or "")
                    if did and did not in by_tpl and did not in excluded:
                        real_oneshots.append(rec)

        return cls.from_records(
            synthetic_by_template=by_tpl,
            real_oneshot_records=real_oneshots,
            zone_config=zone_config,
            quadrant_config=quadrant_config,
        )

    def summary(self) -> dict[str, Any]:
        """Return pool counts by source kind, container bucket, page bucket, and pair capacity."""

        n_synth = sum(1 for e in self.entries if e.source_kind == "synthetic_template")
        n_real = sum(1 for e in self.entries if e.source_kind == "real_oneshot")
        zm_edges = sum(len(v) for v in self._zm_lowers.values())
        qm_upper_edges = sum(len(v) for v in self._qm_rights.values())
        return {
            "total_donors": len(self.entries),
            "synthetic_template_donors": n_synth,
            "real_oneshot_donors": n_real,
            "quadrant_clean_donors": len(self.quad_entries),
            "preindexed_zone_mix_pairs": zm_edges,
            "preindexed_quadrant_upper_pairs": qm_upper_edges,
            "container_buckets": dict(Counter(e.container_bucket for e in self.entries)),
            "page_buckets": dict(Counter(e.page_bucket for e in self.entries)),
        }

    def sample_batch(
        self,
        *,
        n_templates: int,
        mode: MixMode = "zone_mix",
        descendants_per_template: int = 1,
        container_bucket_weights: Mapping[ContainerBucket, float] | None = None,
        page_bucket_weights: Mapping[PageBucket, float] | None = None,
        required_upper_tags: set[str] | None = None,
        required_lower_tags: set[str] | None = None,
        require_multi_descendant_donors: bool = False,
        ocr_noise_policy: PaddleOcrBoxNoisePolicy | None = None,
        jitter_policy: PaddleLayoutJitterPolicy | None = None,
        seed: int = 3499,
        max_attempt_multiplier: int = 25,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Sample a controllable batch of hybrid templates x `descendants_per_template`."""

        if n_templates <= 0 or descendants_per_template <= 0:
            raise ValueError("n_templates and descendants_per_template must be positive")

        t0 = time.perf_counter()
        rng = random.Random(seed)
        req_u = required_upper_tags or set()
        req_l = required_lower_tags or set()
        need_multi = require_multi_descendant_donors or descendants_per_template >= 2

        base_uppers = self.entries if mode == "zone_mix" else self.quad_entries
        eligible_uppers = [
            e
            for e in base_uppers
            if (e.upper_a_eligible if mode == "zone_mix" else e.quad_a_eligible)
            and req_u.issubset(e.tags)
            and (not need_multi or len(e.records) >= 2)
        ]
        if not eligible_uppers:
            raise ValueError(
                f"no eligible upper donors for mode={mode}, required_upper_tags={req_u}"
            )

        def _weight_lower(e: DonorTemplateEntry) -> float:
            w = 1.0
            if container_bucket_weights is not None:
                w *= float(container_bucket_weights.get(e.container_bucket, 0.0))
            if page_bucket_weights is not None:
                w *= float(page_bucket_weights.get(e.page_bucket, 0.0))
            return w

        docs: list[dict[str, Any]] = []
        used_keys: set[tuple[str, ...]] = set()
        attempts = 0
        max_attempts = max(n_templates * max_attempt_multiplier, 200)
        real_donor_docs = 0
        templates_built = 0

        while templates_built < n_templates and attempts < max_attempts:
            attempts += 1
            u = rng.choice(eligible_uppers)

            if mode == "zone_mix":
                cand_lowers = [
                    lo
                    for lo in self._zm_lowers[u.template_id]
                    if req_l.issubset(lo.tags)
                    and (not need_multi or len(lo.records) >= 2)
                    and (u.template_id, lo.template_id) not in used_keys
                ]
                weights = [_weight_lower(lo) for lo in cand_lowers]
                if not cand_lowers or sum(weights) <= 0.0:
                    continue
                lo = rng.choices(cand_lowers, weights=weights, k=1)[0]

                u_pool = list(u.records)
                l_pool = list(lo.records)
                rng.shuffle(u_pool)
                rng.shuffle(l_pool)
                built_for_tpl: list[dict[str, Any]] = []
                used_bls: set[str] = set()
                for di in range(min(descendants_per_template, len(u_pool), len(l_pool))):
                    u_rec = u_pool[di]
                    l_rec = l_pool[di]
                    bl = str(_unwrap_target(u_rec).get("billOfLadingNumber") or "")
                    if bl in used_bls:
                        continue
                    res = generate_zone_mix_sample(
                        upper_donor=u_rec,
                        lower_donor=l_rec,
                        document_id=f"pool_zm_{templates_built:05d}_d{di + 1}",
                        config=self.zone_config,
                        ocr_noise_policy=ocr_noise_policy,
                        jitter_policy=jitter_policy,
                    )
                    if res is not None:
                        built_for_tpl.append(res)
                        used_bls.add(bl)
                if len(built_for_tpl) == descendants_per_template:
                    used_keys.add((u.template_id, lo.template_id))
                    docs.extend(built_for_tpl)
                    templates_built += 1
                    if "real_oneshot" in (u.source_kind, lo.source_kind):
                        real_donor_docs += len(built_for_tpl)
            else:
                q_cfg = self.elastic_config if mode == "boutique_elastic" else self.quadrant_config
                cand_rights = [
                    rt
                    for rt in self._qm_rights[u.template_id]
                    if not need_multi or len(rt.records) >= 2
                ]
                if not cand_rights:
                    continue
                rt = rng.choice(cand_rights)
                cand_lowers = [
                    lo
                    for lo in self._zm_lowers[u.template_id]
                    if lo.template_id != rt.template_id
                    and req_l.issubset(lo.tags)
                    and (not need_multi or len(lo.records) >= 2)
                    and _brands_compatible(u.left_brands, rt.right_brands, lo.lower_brands)
                    and (u.template_id, rt.template_id, lo.template_id) not in used_keys
                ]
                weights = [_weight_lower(lo) for lo in cand_lowers]
                if not cand_lowers or sum(weights) <= 0.0:
                    continue
                lo = rng.choices(cand_lowers, weights=weights, k=1)[0]

                a_pool = list(u.records)
                b_pool = list(rt.records)
                c_pool = list(lo.records)
                rng.shuffle(a_pool)
                rng.shuffle(b_pool)
                rng.shuffle(c_pool)
                built_for_tpl = []
                used_bls = set()
                for di in range(
                    min(descendants_per_template, len(a_pool), len(b_pool), len(c_pool))
                ):
                    bl = str(_unwrap_target(b_pool[di]).get("billOfLadingNumber") or "")
                    if bl in used_bls:
                        continue
                    res = generate_quadrant_mix_sample(
                        left_route_donor=a_pool[di],
                        right_header_donor=b_pool[di],
                        lower_donor=c_pool[di],
                        document_id=f"pool_{mode[:4]}_{templates_built:05d}_d{di + 1}",
                        config=q_cfg,
                        ocr_noise_policy=ocr_noise_policy,
                        jitter_policy=jitter_policy,
                    )
                    if res is not None:
                        built_for_tpl.append(res)
                        used_bls.add(bl)
                if len(built_for_tpl) == descendants_per_template:
                    used_keys.add((u.template_id, rt.template_id, lo.template_id))
                    docs.extend(built_for_tpl)
                    templates_built += 1
                    if "real_oneshot" in (u.source_kind, rt.source_kind, lo.source_kind):
                        real_donor_docs += len(built_for_tpl)

        elapsed = time.perf_counter() - t0
        stats = {
            "mode": mode,
            "templates_requested": n_templates,
            "templates_built": templates_built,
            "docs_generated": len(docs),
            "attempts": attempts,
            "template_accept_rate_pct": round(templates_built / max(attempts, 1) * 100.0, 1),
            "ms_per_doc": round(elapsed * 1000.0 / max(len(docs), 1), 2),
            "real_oneshot_involved_docs": real_donor_docs,
            "container_bucket_dist": dict(Counter(_container_bucket(d["target"]) for d in docs)),
            "page_bucket_dist": dict(Counter(_page_bucket(d) for d in docs)),
        }
        return docs, stats
