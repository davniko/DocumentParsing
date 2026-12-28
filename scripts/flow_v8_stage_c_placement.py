"""Stage C paired cover experiment on saved, unselected two-draw topology panels.

Lock the geometry noise to the original request and draw, independently of batching and of
other requests' failures. Replay synthetic cargo, planned secondary pages and issuer editions
from the two private Stage A/B campaigns. Outputs contain no shipment text.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import resource
import time
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from document_ocr.synthesis.flow_v8 import grammar as g
from document_ocr.synthesis.flow_v8.clerk import clerk_fill_r35_packet
from document_ocr.synthesis.flow_v8.compiler import load_compiled_v8_split
from document_ocr.synthesis.flow_v8.evaluate import extract_16d_geometry_features
from document_ocr.synthesis.flow_v8.flow_model import GLOBAL_FLOW_DIM, sample_flow_v8_heun
from document_ocr.synthesis.flow_v8.packets import (
    FlowV8PacketGenerator,
    _cover_compartment_errors,
    audit_cover_hard_invariants,
    audit_cover_soft_warnings,
)
from document_ocr.synthesis.flow_v8.repro import derive_sub_rng
from document_ocr.synthesis.flow_v8.schema import TABLE_SLOTS
from document_ocr.synthesis.flow_v8.trainer import (
    blueprint_from_flow_sample,
    pack_topologies_to_inference_batch,
)

# Hash the ordered binary digests of the archived packet captures before deserialisation.
_ARCHIVE = "a071b389e98c8edc5a047b15a3dc7d45beb7617954691fefa3e74503cf065e46"
_PANELS = {"replay": 255, "stress": 144, "oracle": 94}


def archived_packets(directory):
    payload = [
        f.read_bytes()
        for campaign in ("replay", "shipped2")
        for f in sorted((directory / campaign).glob("*.pkl"))
    ]
    digest = hashlib.sha256(b"".join(hashlib.sha256(v).digest() for v in payload)).hexdigest()
    if digest != _ARCHIVE:
        raise ValueError(f"Unrecognized packet capture {digest}")
    cases = {}
    for value in payload:
        case = pickle.loads(value)
        req = case["req"]
        if req.topology_mode == "mode_a_lm":
            cases[req.packet_id] = case
    if len(cases) != _PANELS["replay"]:
        raise ValueError("Unexpected Mode A archive size")
    return cases


def read_trials(path, cases):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    panels = {name: defaultdict(set) for name in _PANELS}
    controls = {}
    for r in rows:
        key = (r["panel"], r["id"])
        prompt = r["style"], r["grid"], r["density"]
        if controls.setdefault(key, prompt) != prompt:
            raise ValueError(f"Changed prompt at {key}")
        if r["panel"] == "replay":
            req = cases[r["id"]]["req"]
            if prompt != (req.form_style, req.has_freight_grid, req.density_bucket):
                raise ValueError(f"Original request mismatch at {key}")
        if r["tokens"][: g.PREFIX_LEN] != g.build_conditioning_prefix("cover_bl", *prompt):
            raise ValueError(f"Topology input mismatch at {key}")
        panels[r["panel"]][r["id"]].add(r["attempt"])
        try:
            topo = g.decode_tokens_to_topology(r["tokens"])
        except ValueError as exc:
            errors = [f"parse_error:{exc}"]
        else:
            ok, errors = g.validate_generated_topology(
                topo, expected_page_role="cover_bl", expected_has_freight_grid=r["grid"]
            )
            if ok:
                errors = _cover_compartment_errors(topo, r["grid"])
        if errors != r["errors"]:
            raise ValueError(f"Replay of topology verdict disagrees at {key}")
    if len(rows) != sum(_PANELS.values()) * 2 or any(
        len(panels[name]) != n or any(v != {1, 2} for v in panels[name].values())
        for name, n in _PANELS.items()
    ):
        raise ValueError("Missing or repeated attempts")
    return rows


def noise(rows, width, max_nodes, device):
    """Keep global and table draws independent of tree length and batch composition."""
    if not 0 < width <= g.MAX_SEQ_LEN or max_nodes <= 0:
        raise ValueError("Invalid tree width or sequence budget exceeded")

    def draw(row, namespace, size):
        seed = derive_sub_rng(row["seed"], namespace).getrandbits(63)
        return torch.randn(size, generator=torch.Generator().manual_seed(seed))

    lengths = [GLOBAL_FLOW_DIM, max_nodes, TABLE_SLOTS + 1, TABLE_SLOTS + 1]
    result = torch.stack([draw(r, "stage_c_geometry", sum(lengths)) for r in rows]).to(device)
    global_z, node, cargo, freight = result.split(lengths, dim=1)
    if width > max_nodes:
        # 128 is training padding. Valid inference trees can be longer. Extend
        # with an independent, fixed-length stream up to the DSL token bound.
        extension = torch.stack(
            [draw(r, "stage_c_extra_nodes", g.MAX_SEQ_LEN - max_nodes) for r in rows]
        ).to(device)
        node = torch.cat((node, extension), dim=1)
    return dict(z_global=global_z, z_node=node[:, :width], z_cargo=cargo, z_freight=freight)


@torch.inference_mode()
def place(gen, rows):
    """Trace both pre- and post-physical-contract geometry at the same model endpoint."""
    tops = [g.decode_tokens_to_topology(r["tokens"]) for r in rows]
    pack, flats = pack_topologies_to_inference_batch(tops, device=gen.device)
    z = noise(rows, pack["node_mask"].shape[1], gen.flow_model.cfg.max_nodes, gen.device)
    sample = sample_flow_v8_heun(gen.flow_model, pack, steps=24, z_override=z)
    cpu = {k: v.cpu() for k, v in sample.items()}
    for i, (r, t, f) in enumerate(zip(rows, tops, flats, strict=True)):
        variant = derive_sub_rng(r["seed"], "freight_schema_variant").randrange(3)
        pair = [
            blueprint_from_flow_sample(
                t,
                f,
                cpu,
                i,
                page_id=r["id"] + "_p0",
                snap_spines=False,
                use_physical_contract=fix,
                physical_prior=gen.physical_prior,
                freight_schema_variant=variant,
            )
            for fix in (False, True)
        ]
        raw, bp = pair
        errors = [audit_cover_hard_invariants(b, requested_freight_grid=r["grid"]) for b in pair]
        row = dict(
            r,
            raw=errors[0],
            hard=errors[1],
            soft=audit_cover_soft_warnings(bp),
            leaves=len(bp.regions),
            match=g.density_bucket_for_leaf_count(len(bp.regions), "cover_bl") == r["density"],
        )
        row["boxes"] = [(x.role, x.box) for x in bp.regions]
        row["geometry"] = extract_16d_geometry_features(
            [x.box for x in bp.regions], bp.aspect_ratio
        ).tolist()
        row["moved"] = max(
            abs(a - b)
            for x, y in zip(raw.regions, bp.regions, strict=True)
            for a, b in zip(x.box, y.box, strict=True)
        )
        row["cargo_columns"] = len(bp.cargo_plan.columns) if bp.cargo_plan else 0
        row["title_pt"] = max(
            (
                595.28 / np.clip(bp.aspect_ratio, 0.5, 1.5) * (x.box[3] - x.box[1])
                for x in bp.regions
                if x.role == "document_title"
            ),
            default=0.0,
        )
        yield row, bp


def replace_front(old, cover):
    if old.form_style != cover.form_style or old.has_freight_grid != cover.has_freight_grid:
        raise ValueError("Cover violates request")
    ratio = cover.aspect_ratio
    legal = [replace(p, aspect_ratio=ratio) for p in old.legal_pages()]
    return replace(
        old,
        cover=replace(cover, total_pages=old.total_pages),
        aspect_ratio=ratio,
        riders=tuple(replace(p, aspect_ratio=ratio) for p in old.riders),
        legal_page=legal[0] if legal else None,
        extra_legal_pages=tuple(legal[1:]),
    )


class PacketCheck:
    def __init__(self, gen, cases):
        self.gen = gen
        self.cases = cases
        self.extra = {}

    def rider(self, pkt, seed):
        # The frozen rider generator is a function of seed and packet style.
        # It replaces page aspect *after* sampling, so movement between arms is exact.
        key = (pkt.packet_id, seed)
        original = self.cases[pkt.packet_id]["bundle"].packet
        if len(pkt.riders) < len(original.riders):
            rider = original.riders[len(pkt.riders)]
        else:
            if key not in self.extra:
                self.extra[key] = self.gen.sample_extra_rider(packet=pkt, seed=seed, steps=24)
            rider = self.extra[key]
        return replace(rider, aspect_ratio=pkt.aspect_ratio)

    def fill(self, key, bp):
        case = self.cases[key]
        pkt = replace_front(case["packet"], bp)
        s = case["scen"]
        return clerk_fill_r35_packet(
            pkt,
            s["target"],
            s["render_options"],
            case["meta"],
            seed=case["seed"],
            document_id=key,
            extra_rider_factory=self.rider,
            validate=True,
            use_single_owner_strokes=True,
            stationery_profile=case["profile"],
            measured_print=True,
        )

    def control(self):
        for key, c in self.cases.items():
            b = self.fill(key, c["packet"].cover)
            if any(
                getattr(b, k) != getattr(c["bundle"], k)
                for k in ("document_spec", "blank_document_spec", "conservation")
            ):
                raise ValueError(f"Clerk replay diverged at {key}")


def choose(attempts):
    """As in the packet generator, only soft warnings break ties among valid covers."""
    return min(
        (r for r in attempts if not r["errors"] and not r["hard"]),
        key=lambda r: (len(r["soft"]), r["attempt"]),
        default=None,
    )


def _known_rejection(message: str, packet_id: str) -> bool:
    """Keep terminal geometry rejections in the denominator, surface unexpected faults."""
    page_id, _, reason = message.partition(": ")
    if page_id.startswith(packet_id + "_") and reason.startswith(
        (
            "occupied space beside rider heading",
            "ambiguous rider header owner",
            "disconnected rider header and cargo body",
            "freight grid lacks a plan",
            "no matching freight grid owner",
            "unprintable cargo headers",
            "freight grid heading missing",
            "cargo header does not cover the planned tracks",
        )
    ):
        return True
    return reason.startswith("freight cell failed ") or message.startswith(
        (
            "Freight grid cannot fit readable columns by ",
            "Freight area is too short for a header and one line",
            "Freight grid has no space for a readable total",
        )
    )


def evaluate(gen, checker, trials, batch_size):
    valid = [r for r in trials if not r["errors"]]
    result = {(r["panel"], r["id"], r["attempt"]): (r, None) for r in trials if r["errors"]}
    for start in range(0, len(valid), batch_size):
        for r, bp in place(gen, valid[start : start + batch_size]):
            result[r["panel"], r["id"], r["attempt"]] = r, bp
    for (panel, key, a), (r, _) in sorted(result.items()):
        if a != 1:
            continue
        both = [r, result[panel, key, 2][0]]
        for k in (1, 2):
            winner = choose(both[:k])
            if winner is None or "clerk" in winner or panel != "replay":
                continue
            bp = result[panel, key, winner["attempt"]][1]
            try:
                b = checker.fill(key, bp)
            except ValueError as exc:
                if not _known_rejection(str(exc), key):
                    raise
                winner["clerk"] = {"error": str(exc)}
            else:
                d = b.conservation
                winner["clerk"] = dict(
                    conserved=d.conservation_ok,
                    placed=d.placed_facts,
                    total=d.total_facts,
                    extra=b.overflow_riders_added,
                    contradictions=b.carrier_contradictions,
                )
        yield both


def anonymous_body(tokens):
    return tuple(g.LEAF_UNK_ID if t in g.LEAF_ALL_IDS else t for t in tokens[g.HEADER_LEN : -1])


def real_reference(dataset):
    """Use training scale only. An invariant coordinate supplies no reference scale."""

    def fronts(split):
        return [r for r in load_compiled_v8_split(dataset, split) if r.staged_role == "F"]

    def features(records):
        return np.array(
            [
                extract_16d_geometry_features([r.box for r in p.leaves], p.aspect_ratio)
                for p in records
            ]
        )

    train = fronts("train")
    return (
        features(train).std(axis=0),
        features(fronts("val")),
        {anonymous_body(g.encode_record_to_tokens(p)) for p in train},
    )


def geometry_distance(scale, real, proposed):
    """Signed, U-statistic form of 2E|X-Y| - E|X-X'| - E|Y-Y'|."""

    def within(d):
        return np.linalg.norm(d[:, None] - d[None, :], axis=2).sum() / (len(d) * (len(d) - 1))

    if len(real) < 2 or len(proposed) < 2:
        return None
    keep = scale > 0
    a = real[:, keep] / scale[keep]
    b = proposed[:, keep] / scale[keep]
    return float(2 * np.linalg.norm(a[:, None] - b[None, :], axis=2).mean() - within(a) - within(b))


def summarize(pairs, budget, reference):
    scale, real, known = reference
    draws = [r for pair in pairs for r in pair[:budget] if not r["errors"]]
    selected = [w for pair in pairs if (w := choose(pair[:budget])) is not None]
    bodies = Counter(anonymous_body(w["tokens"]) for w in selected)
    n = len(selected)
    result = dict(
        requests=len(pairs),
        topology=sum(any(not r["errors"] for r in pair[:budget]) for pair in pairs),
        topology_draws_passed=len(draws),
        raw_draws_passed=sum(not r["raw"] for r in draws),
        physical_draws_passed=sum(not r["hard"] for r in draws),
        overrides_won=sum(bool(r["raw"]) and not r["hard"] for r in draws),
        overrides_lost=sum(not r["raw"] and bool(r["hard"]) for r in draws),
        hard_reasons=Counter(e.split(":")[0] for r in draws for e in r["hard"]),
        physical=n,
        density=sum(w["match"] for w in selected),
        no_warnings=sum(not w["soft"] for w in selected),
        density_no_warnings=sum(not w["soft"] and w["match"] for w in selected),
        title_present=sum(bool(w["title_pt"] > 0) for w in selected),
        subtitle_capacity=sum(bool(w["title_pt"] >= 25) for w in selected),
        cargo_counts=Counter(w["cargo_columns"] for w in selected),
        distinct_anonymous=len(bodies),
        novel_anonymous=sum(count for body, count in bodies.items() if body not in known),
        repeated_pair_rate=sum(c * (c - 1) for c in bodies.values()) / (n * (n - 1))
        if n >= 2
        else None,
        geometry_distance=geometry_distance(
            scale, real, np.array([w["geometry"] for w in selected])
        ),
    )
    if pairs[0][0]["panel"] == "replay":
        delivered = [w for w in selected if "error" not in w["clerk"]]
        conserved = [
            w for w in delivered if w["clerk"]["conserved"] and not w["clerk"]["contradictions"]
        ]
        result.update(
            delivered=len(delivered),
            conserved=len(conserved),
            planned_only=sum(not w["clerk"]["extra"] for w in conserved),
            joint=sum(w["match"] for w in conserved),
            joint_planned_only=sum(not w["clerk"]["extra"] and w["match"] for w in conserved),
        )
    return result


def summary(attempts, reference):
    output = {}
    for panel in _PANELS:
        pairs = [p for p in attempts if p[0]["panel"] == panel]
        groups = {"all": pairs}
        for field in ("density", "grid"):
            for value in sorted({p[0][field] for p in pairs}):
                groups[f"{field}_{value}"] = [p for p in pairs if p[0][field] == value]
        output[panel] = {
            name: {budget: summarize(group, budget, reference) for budget in (1, 2)}
            for name, group in groups.items()
        }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--topology", required=True, type=Path)
    parser.add_argument("--flow", required=True, type=Path)
    parser.add_argument(
        "--rider-flow",
        required=True,
        type=Path,
        help="Frozen geometry checkpoint for emergency riders in every arm",
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=480)
    parser.add_argument("trials", nargs="+", type=Path)
    args = parser.parse_args()
    if args.batch_size <= 0:
        raise ValueError("Invalid batch size")
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.11)
    args.out.mkdir(exist_ok=True, parents=True)
    gen = FlowV8PacketGenerator(
        topo_lm_path=args.topology,
        flow_dit_path=args.flow,
        dataset_dir=args.dataset,
        load_compositional=False,
    )
    cases = archived_packets(args.archive)
    # Freeze emergency sheets even in experiments changing the front weights.
    # They use the same physical prior and stay off the shared training GPU.
    riders = FlowV8PacketGenerator(
        topo_lm_path=args.topology,
        flow_dit_path=args.rider_flow,
        dataset_dir=args.dataset,
        load_compositional=False,
        device="cpu",
        fit_prior_from_train=False,
    )
    riders.physical_prior = gen.physical_prior
    checker = PacketCheck(riders, cases)
    reference = real_reference(args.dataset)
    checker.control()
    print("Replayed", len(cases), "archived packets", flush=True)
    for path in args.trials:
        target = args.out / path.name
        if any(
            f.exists()
            for f in (target, target.with_suffix(".summary.json"), target.with_suffix(".meta.json"))
        ):
            raise FileExistsError(target)
        start = time.perf_counter()
        trials = read_trials(path, cases)
        output = list(evaluate(gen, checker, trials, args.batch_size))
        meta = dict(
            source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            flow_sha256=gen.bundle.flow_dit_sha256,
            rider_flow_sha256=riders.bundle.flow_dit_sha256,
            manifest_sha256=gen.bundle.dataset_manifest_sha256,
            topology_sha256=gen.bundle.topo_lm_sha256,
            archive_sha256=_ARCHIVE,
            batch_size=args.batch_size,
            seconds=time.perf_counter() - start,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            peak_cuda_bytes=torch.cuda.max_memory_allocated(),
            overflow_cache=len(checker.extra),
        )
        print(path.name, meta, flush=True)
        target.with_suffix(".summary.json").write_text(
            json.dumps(summary(output, reference), indent=2, allow_nan=False) + "\n"
        )
        target.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        target.write_text("".join(json.dumps(v, allow_nan=False) + "\n" for v in output))


if __name__ == "__main__":
    main()
