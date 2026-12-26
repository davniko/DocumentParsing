"""Reconcile a sealed inventory extraction with native observations and bill peers.

All joins are performed by physical address. Document order, physical source order
and ordered OCR indices are distinct. No private text or OCR crops are exported.
"""

from __future__ import annotations

from collections import Counter

from scripts.r38_supervision import acquire, release
from scripts.r38_supervision.reader_schema import PageEvidence
from scripts.r38_supervision.store import ROOT, address, check, encode, read_checked, sha, table

from . import (
    abstention,
    cell_history,
    focus,
    focus_compare,
    focused,
    geometry,
    ink,
    invariance_check,
    packet,
    resolution,
    rule_audit,
    scope,
    style,
    typography,
)

PEERS = "73a9a15797d19e234af56901818f4172a4f5e8a3b5dd0d1ab56282e5f0e0700b"


def origin(row):
    return row["source_sha256"], row["source_page_index"]


def unique(rows, key=address):
    result = {}
    for row in rows:
        k = key(row)
        check(
            k not in result and row["training_approved"] is False, "Duplicate or approved evidence"
        )
        result[k] = row
    return result


def eligible(plan, members, pages, proposals):
    check(
        members.keys() == pages.keys()
        and proposals.keys()
        == {k for k, row in pages.items() if row["stage_status"] != "unrequested"},
        "Missing pages or detached proposals",
    )
    work = []
    for key, row in members.items():
        p = pages[key]
        active = row["annotation_eligible"] or row["limited_review_eligible"]
        check(
            all(p[f] == v for f, v in plan.corpus.groups[key].items())
            and p["native_ref"] == plan.corpus.db.pages[key]
            and (key in plan.pages) == row["annotation_eligible"]
            and (not active or row["split"] in ("train", "expansion"))
            and (key not in proposals or active),
            "Membership or hold changed",
        )
        proposal = proposals.get(key)
        if proposal is None:
            check(p["proposal_sha256"] is None, "Missing proposal")
            continue
        check(
            p["proposal_sha256"]
            == proposal["proposal_sha256"]
            == sha(encode({k: v for k, v in proposal.items() if k != "proposal_sha256"}))
            and proposal["native_ref"] == p["native_ref"]
            and proposal["split_binding"] == plan.corpus.groups[key]
            and proposal["stage_status"] == p["stage_status"]
            and proposal["use"] == p["use"]
            and origin(proposal) == key,
            "Changed proposal",
        )
        if row["annotation_eligible"]:
            plan.guard(key)
            work.append(key)
        else:
            limits = proposal["scope_limits"]
            check(
                row["limited_review_eligible"]
                and row["use"] in ("fixed", "local")
                and limits["evidence"] == "visible_fixed_print_only"
                and all(
                    limits[f] is False
                    for f in (
                        "packet",
                        "shipment_facts",
                        "entered_values",
                        "absence",
                        "transfer",
                        "static_text_reuse",
                    )
                )
                and proposal["stratum"] == "limited_" + row["use"]
                and proposal["stage_status"] in {"needs_review", "reader_failed"}
                and bool(proposal["reader_errors"])
                == (proposal["regions"] is None)
                == (proposal["stage_status"] == "reader_failed")
                and all(
                    proposal[field] is None
                    for field in (
                        *PageEvidence.model_fields,
                        "visual_defects",
                        "reader_font_family",
                        "cargo_logical_records",
                        "unresolved_record_line_ids",
                    )
                )
                and proposal["masks"]["cargo_logical_records"] is None
                and all(
                    proposal["masks"]["controls"][f] == "unresolved"
                    for f in (*PageEvidence.model_fields, "visual_defects")
                )
                and proposal["reader_evidence"]
                == (None if proposal["reader_errors"] else dict.fromkeys(PageEvidence.model_fields))
                and not proposal["control_spans"]
                and not proposal["control_line_ids"]
                and not proposal["control_issues"]
                and all(
                    not r[k]
                    for r in (proposal["regions"] or ())
                    for k in ("clerk_line_ids", "mixed_line_ids", "mixed_line_splits")
                )
                and "sequence_check" not in proposal,
                "Unmasked limited evidence",
            )
    return sorted(work)


def _records(meta, directory, name):
    return table(ROOT / directory, name + ".jsonl", meta["files"])


def _rejected_cells(checks, calls):
    """Keep earlier answers after ledger authentication, including salvageable retries."""
    rejected = {}
    for key, review in checks.items():
        if not (review["decisions"] or abstention.candidate(review)):
            continue
        prior = review["previous_attempt"]
        while prior is not None:
            if prior["status"] == "answered" and prior["errors"]:
                serial = prior["call_id"]
                rejected.setdefault(key, {})[serial] = calls[serial - 1][4]
            prior = prior["previous_attempt"]
    return rejected


class Evidence:
    def __init__(self, through, digest):
        self.name = f"extraction-{through:05d}"
        self.meta = info = acquire.pinned(self.name, digest)
        calls = scope.snapshot(through)
        check(
            info["parents"]
            == {**release.PARENTS, scope.ORIGINAL: scope.RECEIPT, "membership": scope.MEMBERSHIP}
            and info["use"] == "private_review_only"
            and info["counts"]["calls"] == through
            and info["ledger_sha256"] == sha(encode(calls)),
            "Detached extraction snapshot",
        )
        peers = acquire.pinned("invariance_membership", PEERS)
        check(
            peers["parents"]["membership"] == scope.MEMBERSHIP
            and peers["transfer_approved"] is False,
            "Changed peer analysis",
        )
        # The receipt binds historical code. A later acquisition implementation can
        # only affect a different extraction snapshot.
        self.ev = release.Evidence()
        self.plan = scope.Inventory(self.ev.corpus)
        self.members = self.plan.authority
        self.peers = unique(_records(peers, "invariance_membership", "pages"))

        def read(name):
            return _records(info, self.name, name)

        self.pages = unique(read("pages"))
        self.docs = unique(read("documents"), lambda r: r["pdf_id"])
        self.proposals = unique(read("proposals"), origin)
        self.checks = unique(read("cell_reviews"), lambda r: address(r["binding"]))
        self.attributes = unique(
            read("attribute_reviews") if "attribute_reviews.jsonl" in info["files"] else (),
            lambda r: address(r["binding"]),
        )
        attribute_ids = {entry[0] for entry in calls if entry[1].get("task") == "attribute_review"}
        claimed = set()
        self.rejected_attributes = {}
        for key, record in self.attributes.items():
            check(
                self.members[key]["annotation_lane"] in ("known_form", "development")
                and self.proposals[key]["stratum"] != "exposed"
                and self.proposals[key]["regions"],
                "Unapproved attribute scope",
            )
            while record:
                serial = record["call_id"]
                check(serial in attribute_ids and serial not in claimed, "Unknown attribute call")
                _, binding, status, cost, data = calls[serial - 1]
                check(
                    address(binding) == key
                    and record["binding"] == binding
                    and binding["proposal_sha256"] == self.proposals[key]["proposal_sha256"]
                    and record["training_approved"] is False
                    and record["status"] == status
                    and record["cost_or_reservation_nano"] == cost
                    and record["response_sha256"] == sha(encode(data)),
                    "Unbound attribute review",
                )
                claimed.add(serial)
                if status == "answered" and record["errors"]:
                    self.rejected_attributes.setdefault(key, {})[serial] = data
                record = record["previous_attempt"]
        check(
            claimed == attribute_ids
            and len(self.attributes) == info["counts"].get("attribute_reviews", 0)
            and sum(bool(r["decisions"]) for r in self.attributes.values())
            == info["counts"].get("attribute_decisions", 0),
            "Missing attribute review",
        )
        self.focus = unique(read("focused_reviews"), lambda r: address(r["binding"]))
        cell_history.verify_calls(self, calls)
        self.rejected_cells = _rejected_cells(self.checks, calls)
        self.rejections = {
            k: calls[item["call_id"] - 1]
            for k, item in self.checks.items()
            if abstention.candidate(item)
        }
        del calls
        self.pairs = unique(read("pairs"), lambda r: address(r["binding"]))
        read_checked(ROOT / self.name / "queues.jsonl", info["files"]["queues.jsonl"])
        self.work = eligible(self.plan, self.members, self.pages, self.proposals)
        keys = set(self.work)
        check(
            self.peers.keys() == self.plan.pages.keys()
            and self.checks.keys() <= keys
            and self.attributes.keys() <= keys
            and self.focus.keys() <= keys
            and len(self.focus) == info["counts"]["focused_reviews"]
            and all(self.proposals[k]["regions"] for k in self.focus)
            and all(self.proposals[k]["regions"] for k in self.checks)
            and self.pairs.keys() == {k for k in keys if "sequence_check" in self.proposals[k]}
            and len(self.proposals) == info["counts"]["attempted"]
            and len(self.docs) == info["counts"]["documents"]
            and sum(d["n_occurrences"] for d in self.docs.values()) == info["counts"]["occurrences"]
            and Counter(
                origin(p)
                for d in self.docs.values()
                for p in d["pages"]
                if p["artwork"] == "primary"
            )
            == Counter(self.pages.keys()),
            "Missing physical observations or document references",
        )

    def sequence(self, doc):
        if doc["use"] != "bill":
            return dict(
                pdf_id=doc["pdf_id"],
                use=doc["use"],
                split=doc["split"],
                scope=doc["use"],
                restrictions=["no_packet_permission"],
                training_approved=False,
                sequence_supported=False,
                page_role_sequence=None,
            )
        ordered = [origin(m) for m in doc["pages"] if m["proposal_sha256"] is not None]
        for key in ordered:
            self.plan.guard(key)
        return packet.analyze(
            doc,
            [self.proposals[k] for k in ordered],
            [self.pairs[k] for k in ordered if k in self.pairs],
            native_pages={k: self.ev.corpus.db.get(k) for k in ordered},
        )

    def measure(self, key):
        self.plan.guard(key)
        corpus = self.ev.corpus
        p = self.proposals[key]
        page = corpus.page(key)
        vector = self.ev.vec.get(key)
        image = corpus.image(key)
        rules = rule_audit.analyze(page, p, image, vector, self.ev.wired[key]["candidates"])
        variation = invariance_check.analyze_membership(p, self.peers[key])
        row = dict(
            sha256=key[0],
            page_index=key[1],
            pdf_id=p["pdf_id"],
            logical_index=p["page_index"],
            proposal_sha256=p["proposal_sha256"],
            annotation_lane=self.members[key]["annotation_lane"],
            stage_status=p["stage_status"],
            training_approved=False,
            rules=rules,
            variation=variation,
            ink=None,
            typography=None,
            semantic=None,
            style=None,
            allocation=None,
            comparison_derivation=None,
            targeted=None,
        )
        if p["regions"]:
            proof = self.ev.history.spans(key, page)
            review = self.checks.get(key)
            if key in self.rejections:
                review, row["comparison_derivation"] = abstention.reconcile(
                    page, p, proof, review, self.rejections[key]
                )
            claimed = resolution.analyze(page, p, review, proof)
            physical = ink.analyze(page, p, image)
            types = typography.analyze(page, p, vector)
            features = style.analyze(page, p, types, physical, claimed, vector)
            check(
                rules["deskewed_bgr_sha256"] == physical["deskewed_bgr_sha256"]
                and {r["id"] for r in types["regions"]} == {r["id"] for r in p["regions"]},
                "Independent page checks disagree on source or regions",
            )
            row["allocation"] = geometry.analyze(page, p, image, physical)
            row.update(ink=physical, typography=types, semantic=claimed, style=features)
            if key in self.focus:
                result = self.focus[key]
                prior = focused._prior(self.checks.get(key), result["binding"]["through"])
                job = focus.plan(page, p, prior, proof, self.members[key])
                row["targeted"] = focus_compare.analyze(page, row, p, result, job)
        return row
