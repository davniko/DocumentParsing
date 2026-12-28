"""Stage 1: Exact reversible canonical topology DSL, syntax FSM, and policy verifier.

Fixes defect D5 permanently:
1. Cleanly separates **Canonical Syntax** (100% exact forced-token reachability across all 3,299
   canonicalized multi-page trees: leading spacers, horizontal roots, up to 24 children, depth
   up to 8, 2-7+ columns, freight panels independent of monetary grids, all 4 page roles) from
   **Generation Policy** (cover core3 obligations, zero mixed vessel contradictions, zero
   unknown roles/counts at inference, explicit complete-tree acceptance accounting).
2. Exposes exact whole-page topology signatures and `>=5`-leaf subtree motif extractors so
   Stage-1 novelty and motif reuse are benchmarked apples-to-apples against real validation.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from document_ocr.synthesis.flow_v8.schema import (
    CORE_COVER_ROLES,
    FORM_STYLES,
    PAGE_ROLES,
    SEMANTIC_ROLES,
    CompiledPageRecord,
    GuillotineNode,
    TableTrackEvidence,
)
from document_ocr.synthesis.flow_v8.tree_codec import canonicalize_tree

# Exact structural ceilings measured across all 3,299 canonicalized R38 multi-page trees
# (observed max_depth=7, max_branch=23, max_tree_tokens=149).
MAX_TREE_DEPTH: int = 8
MAX_BRANCH_CHILDREN: int = 24
MAX_SEQ_LEN: int = 224

DENSITY_BUCKETS: tuple[str, ...] = ("sparse", "medium", "dense")
OCCUPIED_UNKNOWN_ROLE: str = "[OCCUPIED_UNKNOWN]"

# Observed repeatable roles permitted multiple times during generation (singleton roles cap at 1).
GENERATION_ROLE_CAPS: dict[str, int] = {
    "other_static_box": 8,
    "other_ref_box": 6,
    "legal_prose": 6,
    "freight_payable": 4,
    "freight_charges": 3,
    "other_route_box": 4,
    "export_refs": 3,
    "brand_logo": 1,
    "signature": 3,
    "document_title": 2,
    "bl_number": 2,
    "carrier_header_info": 1,
    "movement_or_service_type": 2,
    "sob_stamp": 2,
    "carrier_receipt": 2,
    "container_schedule_band": 2,
    "freight_totals": 2,
    "notify": 1,
    "also_notify": 2,
    "booking_ref": 2,
    "page_number": 2,
    "legal_col_1": 2,
    "legal_col_2": 2,
    "legal_col_3": 2,
}

# Build closed deterministic token vocabulary.
_SPECIAL_TOKENS: tuple[str, ...] = (
    "<PAD>",
    "<BOS>",
    "<EOS>",
    "OPEN_V",
    "OPEN_H",
    "CLOSE",
    "SPACER",
)
_PR_TOKENS: tuple[str, ...] = tuple(f"PR:{r}" for r in PAGE_ROLES)
_STYLE_TOKENS: tuple[str, ...] = tuple(f"STYLE:{s}" for s in (*FORM_STYLES, "unknown"))
_FRGRID_TOKENS: tuple[str, ...] = ("FRGRID:0", "FRGRID:1", "FRGRID:unknown")
_DENS_TOKENS: tuple[str, ...] = tuple(f"DENS:{d}" for d in DENSITY_BUCKETS)
_CCOL_TOKENS: tuple[str, ...] = (*(f"CCOL:{k}" for k in range(8)), "CCOL:UNK")
_FCOL_TOKENS: tuple[str, ...] = (*(f"FCOL:{k}" for k in range(8)), "FCOL:UNK")
_LEAF_TOKENS: tuple[str, ...] = (
    *(f"LEAF:{r}" for r in SEMANTIC_ROLES),
    f"LEAF:{OCCUPIED_UNKNOWN_ROLE}",
)

VOCAB: tuple[str, ...] = (
    *_SPECIAL_TOKENS,
    *_PR_TOKENS,
    *_STYLE_TOKENS,
    *_FRGRID_TOKENS,
    *_DENS_TOKENS,
    *_CCOL_TOKENS,
    *_FCOL_TOKENS,
    *_LEAF_TOKENS,
)
TOKEN_TO_ID: dict[str, int] = {tok: idx for idx, tok in enumerate(VOCAB)}
ID_TO_TOKEN: dict[int, str] = {idx: tok for idx, tok in enumerate(VOCAB)}
VOCAB_SIZE: int = len(VOCAB)

PAD_ID: int = TOKEN_TO_ID["<PAD>"]
BOS_ID: int = TOKEN_TO_ID["<BOS>"]
EOS_ID: int = TOKEN_TO_ID["<EOS>"]
OPEN_V_ID: int = TOKEN_TO_ID["OPEN_V"]
OPEN_H_ID: int = TOKEN_TO_ID["OPEN_H"]
CLOSE_ID: int = TOKEN_TO_ID["CLOSE"]
SPACER_ID: int = TOKEN_TO_ID["SPACER"]
CCOL_UNK_ID: int = TOKEN_TO_ID["CCOL:UNK"]
FCOL_UNK_ID: int = TOKEN_TO_ID["FCOL:UNK"]
LEAF_UNK_ID: int = TOKEN_TO_ID[f"LEAF:{OCCUPIED_UNKNOWN_ROLE}"]

PR_TOKEN_IDS: frozenset[int] = frozenset(TOKEN_TO_ID[t] for t in _PR_TOKENS)
STYLE_TOKEN_IDS: frozenset[int] = frozenset(TOKEN_TO_ID[t] for t in _STYLE_TOKENS)
FRGRID_TOKEN_IDS: frozenset[int] = frozenset(TOKEN_TO_ID[t] for t in _FRGRID_TOKENS)
DENS_TOKEN_IDS: frozenset[int] = frozenset(TOKEN_TO_ID[t] for t in _DENS_TOKENS)
CCOL_TOKEN_IDS: tuple[int, ...] = tuple(TOKEN_TO_ID[t] for t in _CCOL_TOKENS)
FCOL_TOKEN_IDS: tuple[int, ...] = tuple(TOKEN_TO_ID[t] for t in _FCOL_TOKENS)
LEAF_KNOWN_IDS: tuple[int, ...] = tuple(TOKEN_TO_ID[f"LEAF:{r}"] for r in SEMANTIC_ROLES)
LEAF_ALL_IDS: tuple[int, ...] = (*LEAF_KNOWN_IDS, LEAF_UNK_ID)
ID_TO_LEAF_ROLE: dict[int, str] = {
    TOKEN_TO_ID[f"LEAF:{r}"]: r for r in (*SEMANTIC_ROLES, OCCUPIED_UNKNOWN_ROLE)
}

PREFIX_LEN: int = 5  # <BOS>, PR, STYLE, FRGRID, DENS
HEADER_LEN: int = 7  # PREFIX_LEN + CCOL + FCOL


def density_bucket_for_leaf_count(n_leaves: int, page_role: str) -> str:
    """Bucket total leaf count cleanly per page role so conditioning stays balanced."""
    if page_role == "cover_bl":
        if n_leaves <= 22:
            return "sparse"
        if n_leaves <= 32:
            return "medium"
        return "dense"
    if n_leaves <= 8:
        return "sparse"
    if n_leaves <= 18:
        return "medium"
    return "dense"


def build_conditioning_prefix(
    page_role: str,
    form_style: str | None,
    has_freight_grid: bool | None,
    density_bucket: str,
) -> list[int]:
    """Build the 5-token prompt prefix `[<BOS>, PR, STYLE, FRGRID, DENS]`."""
    if page_role not in PAGE_ROLES or density_bucket not in DENSITY_BUCKETS:
        raise ValueError(f"Unknown topology controls {page_role=}, {density_bucket=}")
    if form_style is not None and form_style not in FORM_STYLES:
        raise ValueError(f"Unknown form style {form_style!r}")
    if has_freight_grid is not None and not isinstance(has_freight_grid, bool):
        raise ValueError(f"Invalid grid control {has_freight_grid!r}")
    st = "unknown" if form_style is None else form_style
    fg = "unknown" if has_freight_grid is None else ("1" if has_freight_grid else "0")
    return [
        BOS_ID,
        TOKEN_TO_ID[f"PR:{page_role}"],
        TOKEN_TO_ID[f"STYLE:{st}"],
        TOKEN_TO_ID[f"FRGRID:{fg}"],
        TOKEN_TO_ID[f"DENS:{density_bucket}"],
    ]


@dataclass(frozen=True, slots=True)
class CountCondition:
    """The structural size for conditioning and the independent observation used for loss.

    constraint = -1 ignores the target, 0 scores a point, m > 0 scores the event K >= m.
    A proposal can supply an input shape without acquiring a terminal count label.
    """

    count: int | None
    constraint: int
    source: str

    @property
    def lower_bound(self) -> int | None:
        return self.constraint if self.constraint > 0 else None


@dataclass(frozen=True, slots=True)
class RecordConditions:
    form_style: str | None
    has_freight_grid: bool | None
    cargo: CountCondition
    freight: CountCondition


def resolve_count(
    track: TableTrackEvidence, *, absent: bool = False, absence_certified: bool = False
) -> CountCondition:
    """Keep provenance even when a count and a lower bound have the same numeral."""
    exact = track.exact_count
    lower = track.lower_bound_count
    agreed = track.corroborated_count
    proposed = track.proposal_col_count
    max_count = len(CCOL_TOKEN_IDS) - 2  # zero and unknown also have tokens
    for value, minimum in ((exact, 0), (lower, 1), (agreed, 1)):
        if value is not None and not (minimum <= value <= max_count):
            raise ValueError(f"Unsupported {track.name} observation {value}")
    if proposed < 0:
        raise ValueError(f"Negative {track.name} proposal size")
    if lower is not None and any(k is not None and k < lower for k in (exact, agreed)):
        raise ValueError(f"{track.name} count below observed prefix")
    if exact is not None and agreed is not None and exact != agreed:
        raise ValueError(f"{track.name} terminal and grouped counts disagree")
    if absent and (exact or lower or agreed):
        raise ValueError(f"Absent {track.name} contradicts positive table evidence")
    if exact is not None:
        return CountCondition(exact, 0, "terminal")
    if absent:
        return CountCondition(0, 0 if absence_certified else -1, "control_absent")
    if lower is not None:
        return CountCondition(agreed if agreed is not None else lower, lower, "censored")
    if agreed is not None:
        return CountCondition(agreed, 0, "corroborated")
    if 2 <= proposed <= max_count:
        return CountCondition(proposed, -1, "proposal")
    return CountCondition(None, -1, "unsupported" if proposed else "unknown")


def resolve_record_conditions(
    record: CompiledPageRecord, *, use_v2_only_controls: bool = False
) -> RecordConditions:
    """One conditioning contract for both packers, distinct from certified head targets."""
    style = record.form_style_v2
    freight = record.has_freight_table_v2
    if not use_v2_only_controls:
        if style is None:
            style = record.form_style_proposal
        if freight is None:
            freight = record.has_freight_table_proposal
    cargo = resolve_count(record.cargo_table, absent=record.effective_page_role == "legal_terms")
    ledger = resolve_count(
        record.freight_table,
        absent=freight is False,
        absence_certified=record.has_freight_table_v2 is False,
    )
    return RecordConditions(style, freight, cargo, ledger)


def encode_tree_body_tokens(
    node: GuillotineNode,
    leaf_roles_by_idx: dict[int, str] | None = None,
) -> list[int]:
    """Serialize a canonicalized `GuillotineNode` into reversible pre-order DSL tokens."""
    out: list[int] = []

    def _visit(curr: GuillotineNode) -> None:
        if curr.kind == "spacer":
            out.append(SPACER_ID)
            return
        if curr.kind == "leaf":
            assert curr.leaf_idx is not None
            role = (
                leaf_roles_by_idx[curr.leaf_idx]
                if leaf_roles_by_idx is not None and curr.leaf_idx in leaf_roles_by_idx
                else (curr.role or OCCUPIED_UNKNOWN_ROLE)
            )
            tok = (
                f"LEAF:{role}" if f"LEAF:{role}" in TOKEN_TO_ID else f"LEAF:{OCCUPIED_UNKNOWN_ROLE}"
            )
            out.append(TOKEN_TO_ID[tok])
            return
        out.append(OPEN_V_ID if curr.kind == "V" else OPEN_H_ID)
        for child in curr.children:
            _visit(child)
        out.append(CLOSE_ID)

    _visit(node)
    return out


def encode_record_to_tokens(
    record: CompiledPageRecord,
    *,
    use_v2_only_controls: bool = False,
) -> list[int]:
    """Encode a `CompiledPageRecord` into `[PREFIX(5), CCOL, FCOL, ...TREE..., <EOS>]`."""
    controls = resolve_record_conditions(record, use_v2_only_controls=use_v2_only_controls)
    return encode_conditioned_record(record, controls)


def encode_conditioned_record(record: CompiledPageRecord, controls: RecordConditions) -> list[int]:
    page_role = record.effective_page_role
    dens = density_bucket_for_leaf_count(len(record.leaves), page_role)
    prefix = build_conditioning_prefix(
        page_role, controls.form_style, controls.has_freight_grid, dens
    )
    cc, fc = controls.cargo.count, controls.freight.count
    ccol_id = CCOL_UNK_ID if cc is None else CCOL_TOKEN_IDS[cc]
    fcol_id = FCOL_UNK_ID if fc is None else FCOL_TOKEN_IDS[fc]

    # Preserve exact V2 role grants and explicit [OCCUPIED_UNKNOWN] on conflicted leaves!
    leaf_roles = {idx: leaf.structural_role for idx, leaf in enumerate(record.leaves)}
    canon = canonicalize_tree(record.tree)
    body = encode_tree_body_tokens(canon, leaf_roles)
    return [*prefix, ccol_id, fcol_id, *body, EOS_ID]


@dataclass(frozen=True, slots=True)
class DecodedTopology:
    """Reversible parsed output of a Flow V8 topology token sequence."""

    page_role: str
    form_style: str | None
    has_freight_grid: bool | None
    density_bucket: str
    cargo_cols: int | None
    freight_cols: int | None
    tree: GuillotineNode
    leaf_roles: tuple[str, ...]


def decode_tokens_to_topology(tokens: Sequence[int]) -> DecodedTopology:
    """Parse a complete `[PREFIX(5), CCOL, FCOL, ...TREE..., <EOS>]` sequence loudly."""
    seq = [int(t) for t in tokens if int(t) != PAD_ID]
    if len(seq) < HEADER_LEN + 2:
        raise ValueError(f"Sequence too short ({len(seq)} tokens) to hold a valid topology")
    if seq[0] != BOS_ID or seq[-1] != EOS_ID:
        raise ValueError(
            f"Sequence must start with <BOS> and end with <EOS>, got {seq[0]}..{seq[-1]}"
        )

    pr_tok = ID_TO_TOKEN[seq[1]]
    st_tok = ID_TO_TOKEN[seq[2]]
    fg_tok = ID_TO_TOKEN[seq[3]]
    dn_tok = ID_TO_TOKEN[seq[4]]
    cc_tok = ID_TO_TOKEN[seq[5]]
    fc_tok = ID_TO_TOKEN[seq[6]]

    if not (
        pr_tok.startswith("PR:")
        and st_tok.startswith("STYLE:")
        and fg_tok.startswith("FRGRID:")
        and dn_tok.startswith("DENS:")
        and cc_tok.startswith("CCOL:")
        and fc_tok.startswith("FCOL:")
    ):
        raise ValueError(f"Malformed topology header tokens: {seq[:7]}")

    page_role = pr_tok[3:]
    st_val = st_tok[6:]
    form_style = None if st_val == "unknown" else st_val
    fg_val = fg_tok[7:]
    has_freight_grid = None if fg_val == "unknown" else (fg_val == "1")
    density_bucket = dn_tok[5:]
    cargo_cols = None if cc_tok == "CCOL:UNK" else int(cc_tok[5:])
    freight_cols = None if fc_tok == "FCOL:UNK" else int(fc_tok[5:])

    body = seq[HEADER_LEN:-1]
    leaf_roles: list[str] = []
    pos = 0

    def _parse_node() -> GuillotineNode:
        nonlocal pos
        if pos >= len(body):
            raise ValueError("Unexpected end of token body inside tree parse")
        tid = body[pos]
        pos += 1
        if tid == SPACER_ID:
            return GuillotineNode(kind="spacer")
        if tid in ID_TO_LEAF_ROLE:
            role = ID_TO_LEAF_ROLE[tid]
            leaf_idx = len(leaf_roles)
            leaf_roles.append(role)
            return GuillotineNode(
                kind="leaf", leaf_idx=leaf_idx, region_id=f"L{leaf_idx:02d}", role=role
            )
        if tid in (OPEN_V_ID, OPEN_H_ID):
            axis = "V" if tid == OPEN_V_ID else "H"
            kids: list[GuillotineNode] = []
            while pos < len(body) and body[pos] != CLOSE_ID:
                kids.append(_parse_node())
            if pos >= len(body) or body[pos] != CLOSE_ID:
                raise ValueError(f"Unclosed {axis} branch at position {pos}")
            pos += 1
            if len(kids) < 2:
                raise ValueError(f"Branch {axis} closed with fewer than 2 children ({len(kids)})")
            eq_ratios = tuple(1.0 / len(kids) for _ in kids)
            return GuillotineNode(kind=axis, ratios=eq_ratios, children=tuple(kids))
        raise ValueError(f"Unexpected token {ID_TO_TOKEN.get(tid, tid)!r} at body pos {pos - 1}")

    root = _parse_node()
    if pos != len(body):
        raise ValueError(f"Trailing tokens after root closed: consumed {pos}/{len(body)}")
    if root.kind == "spacer":
        raise ValueError("Root node cannot be a bare SPACER")

    return DecodedTopology(
        page_role=page_role,
        form_style=form_style,
        has_freight_grid=has_freight_grid,
        density_bucket=density_bucket,
        cargo_cols=cargo_cols,
        freight_cols=freight_cols,
        tree=root,
        leaf_roles=tuple(leaf_roles),
    )


@dataclass(slots=True)
class _FrameState:
    axis: str  # "V" or "H"
    n_children: int = 0
    has_non_spacer: bool = False
    last_was_spacer: bool = False


class CanonicalTreeSyntaxFSM:
    """Exact stateful grammar mask separating pure canonical syntax from generation policy.

    - `enforce_generation_policy=False`: admits 100.0% of canonicalized real R38 trees (used to
      prove exact corpus reachability BEFORE training!).
    - `enforce_generation_policy=True`: additionally prevents `[OCCUPIED_UNKNOWN]`, `<UNK>`
      counts, mixed vessel contradictions, invalid freight counts, and runaway role duplication
      during autoregressive sampling.
    """

    def __init__(
        self,
        *,
        page_role: str = "cover_bl",
        has_freight_grid: bool | None = None,
        max_seq_len: int = MAX_SEQ_LEN,
        max_depth: int = MAX_TREE_DEPTH,
        max_branch: int = MAX_BRANCH_CHILDREN,
        enforce_generation_policy: bool = False,
    ) -> None:
        self.page_role = page_role
        self.has_freight_grid = has_freight_grid
        self.max_seq_len = max_seq_len
        self.max_depth = max_depth
        self.max_branch = max_branch
        self.enforce_generation_policy = enforce_generation_policy

        self.step: int = 0
        self.stack: list[_FrameState] = []
        self.root_started: bool = False
        self.root_done: bool = False
        self.eos_seen: bool = False
        self.role_counts: Counter[str] = Counter()

    def _min_tokens_to_close_all(self) -> int:
        """Exact minimum tokens needed to legally close every open branch plus `<EOS>`."""
        needed = 1  # <EOS>
        for fr in self.stack:
            # Need at least 2 children total, at least 1 non-spacer, plus CLOSE.
            missing_children = max(0, 2 - fr.n_children)
            if missing_children == 0 and not fr.has_non_spacer:
                missing_children = 1
            needed += missing_children + 1
        return needed

    def allowed_next_tokens(self) -> list[int]:
        """Return the exact sorted list of valid next token IDs at the current step."""
        if self.step == 0:
            return [BOS_ID]
        if self.step == 1:
            return sorted(PR_TOKEN_IDS)
        if self.step == 2:
            return sorted(STYLE_TOKEN_IDS)
        if self.step == 3:
            return sorted(FRGRID_TOKEN_IDS)
        if self.step == 4:
            return sorted(DENS_TOKEN_IDS)
        if self.step == 5:
            # CCOL token
            if not self.enforce_generation_policy:
                return list(CCOL_TOKEN_IDS)
            if self.page_role == "legal_terms":
                return [TOKEN_TO_ID["CCOL:0"]]
            return [TOKEN_TO_ID[f"CCOL:{k}"] for k in range(2, 8)]
        if self.step == 6:
            # FCOL token
            if not self.enforce_generation_policy:
                return list(FCOL_TOKEN_IDS)
            if self.has_freight_grid is False or self.page_role != "cover_bl":
                return [TOKEN_TO_ID["FCOL:0"]]
            if self.has_freight_grid is True:
                return [TOKEN_TO_ID[f"FCOL:{k}"] for k in range(2, 8)]
            return [TOKEN_TO_ID["FCOL:0"], *(TOKEN_TO_ID[f"FCOL:{k}"] for k in range(2, 8))]

        if self.eos_seen:
            return []
        if self.root_done:
            return [EOS_ID]

        remaining = self.max_seq_len - self.step
        if not self.root_started:
            # Root can be OPEN_V, OPEN_H, or single LEAF (never SPACER or CLOSE).
            allowed = [OPEN_V_ID, OPEN_H_ID]
            if not self.enforce_generation_policy:
                allowed.extend(LEAF_ALL_IDS)
            elif self.page_role == "legal_terms":
                allowed.extend(self._allowed_leaf_ids())
            return sorted(allowed)

        assert self.stack, "Root started but not done must have non-empty stack"
        top = self.stack[-1]
        allowed_set: set[int] = set()

        # Can we close `top` right now?
        can_close_top = top.n_children >= 2 and top.has_non_spacer
        if can_close_top:
            allowed_set.add(CLOSE_ID)

        # Compute remaining budget after adding one child to `top`.
        # If adding a leaf/spacer (+1 token), how many tokens are still needed to finish?
        min_after_leaf = self._min_tokens_if_add_child(is_spacer=False, is_branch=False)
        min_after_spacer = self._min_tokens_if_add_child(is_spacer=True, is_branch=False)
        min_after_branch = self._min_tokens_if_add_child(is_spacer=False, is_branch=True)

        can_add_child = top.n_children < self.max_branch
        if can_add_child and remaining >= 1 + min_after_leaf:
            allowed_set.update(self._allowed_leaf_ids())

        # Spacer allowed if not adjacent to previous spacer and we still can satisfy non-spacer rule
        if (
            can_add_child
            and not top.last_was_spacer
            and remaining >= 1 + min_after_spacer
            and (top.has_non_spacer or top.n_children + 1 < self.max_branch)
        ):
            allowed_set.add(SPACER_ID)

        # Sub-branch allowed strictly on alternating axis (canonical tree!) and within depth/budget
        if can_add_child and len(self.stack) < self.max_depth and remaining >= 1 + min_after_branch:
            allowed_set.add(OPEN_H_ID if top.axis == "V" else OPEN_V_ID)

        # Safety fallback: if generation policy caps blocked all leaves while frame needs closing,
        # never deadlock; allow a general static/ref box.
        if not allowed_set:
            if can_close_top:
                allowed_set.add(CLOSE_ID)
            else:
                allowed_set.add(TOKEN_TO_ID["LEAF:other_static_box"])

        return sorted(allowed_set)

    def _min_tokens_if_add_child(self, *, is_spacer: bool, is_branch: bool) -> int:
        needed = 1  # <EOS>
        for idx, fr in enumerate(self.stack):
            nc = fr.n_children + (1 if idx == len(self.stack) - 1 else 0)
            hns = fr.has_non_spacer or (idx == len(self.stack) - 1 and not is_spacer)
            miss = max(0, 2 - nc)
            if miss == 0 and not hns:
                miss = 1
            needed += miss + 1
        if is_branch:
            # New opened branch needs at least 2 leaves + CLOSE = 3 tokens.
            needed += 3
        return needed

    def _allowed_leaf_ids(self) -> list[int]:
        if not self.enforce_generation_policy:
            return list(LEAF_ALL_IDS)
        has_vv = self.role_counts["vessel_voyage"] > 0
        has_split_v = self.role_counts["vessel_only"] > 0 or self.role_counts["voyage_only"] > 0
        out: list[int] = []
        for tid in LEAF_KNOWN_IDS:
            role = ID_TO_LEAF_ROLE[tid]
            cap = GENERATION_ROLE_CAPS.get(role, 1)
            if self.role_counts[role] >= cap:
                continue
            # Clean mutual vessel exclusion!
            if role == "vessel_voyage" and has_split_v:
                continue
            if role in ("vessel_only", "voyage_only") and has_vv:
                continue
            out.append(tid)
        return out

    def step_token(self, token_id: int) -> None:
        """Advance FSM by one token; raises loudly if token violates syntax/policy."""
        allowed = self.allowed_next_tokens()
        if token_id not in allowed:
            tok_name = ID_TO_TOKEN.get(token_id, str(token_id))
            raise ValueError(
                f"Token {tok_name!r} (id={token_id}) disallowed at step {self.step} "
                f"(stack_depth={len(self.stack)}, policy={self.enforce_generation_policy})"
            )

        if self.step == 1:
            self.page_role = ID_TO_TOKEN[token_id][3:]
        elif self.step == 3:
            fg_s = ID_TO_TOKEN[token_id][7:]
            self.has_freight_grid = None if fg_s == "unknown" else (fg_s == "1")
        elif self.step >= HEADER_LEN:
            if token_id == EOS_ID:
                self.root_done = True
                self.eos_seen = True
            elif token_id in (OPEN_V_ID, OPEN_H_ID):
                axis = "V" if token_id == OPEN_V_ID else "H"
                if self.stack:
                    top = self.stack[-1]
                    top.n_children += 1
                    top.has_non_spacer = True
                    top.last_was_spacer = False
                self.root_started = True
                self.stack.append(_FrameState(axis=axis))
            elif token_id == CLOSE_ID:
                self.stack.pop()
                if not self.stack:
                    self.root_done = True
            elif token_id == SPACER_ID:
                top = self.stack[-1]
                top.n_children += 1
                top.last_was_spacer = True
            elif token_id in ID_TO_LEAF_ROLE:
                role = ID_TO_LEAF_ROLE[token_id]
                self.role_counts[role] += 1
                if not self.root_started:
                    self.root_started = True
                    self.root_done = True
                else:
                    top = self.stack[-1]
                    top.n_children += 1
                    top.has_non_spacer = True
                    top.last_was_spacer = False

        self.step += 1


def verify_syntax_reachability(tokens: Sequence[int]) -> tuple[bool, str | None]:
    """Verify exact forced-token reachability through `CanonicalTreeSyntaxFSM` (syntax mode)."""
    fsm = CanonicalTreeSyntaxFSM(enforce_generation_policy=False)
    for tid in tokens:
        try:
            fsm.step_token(int(tid))
        except ValueError as exc:
            return False, str(exc)
    if not (fsm.root_done and fsm.eos_seen):
        return False, "Sequence ended without closing root + exact terminal <EOS>"
    return True, None


def validate_generated_topology(
    topo: DecodedTopology,
    *,
    expected_page_role: str | None = None,
    expected_has_freight_grid: bool | None = None,
) -> tuple[bool, list[str]]:
    """Strict post-parse semantic policy validator for Mode A and Mode B generated topologies."""
    errors: list[str] = []
    roles = Counter(topo.leaf_roles)

    if OCCUPIED_UNKNOWN_ROLE in roles:
        errors.append("contains_occupied_unknown")
    if expected_page_role is not None and topo.page_role != expected_page_role:
        errors.append(f"page_role_mismatch:{topo.page_role}!={expected_page_role}")
    if expected_has_freight_grid is not None and topo.has_freight_grid != expected_has_freight_grid:
        errors.append("freight_grid_control_mismatch")

    # Vessel mutual exclusion checked on COMPLETE tree (fixes Mode B post-footer bug!)
    if roles["vessel_voyage"] > 0 and (roles["vessel_only"] > 0 or roles["voyage_only"] > 0):
        errors.append("mixed_vessel_contradiction")

    # Freight grid column count & owner compliance
    if topo.has_freight_grid is False and topo.freight_cols not in (None, 0):
        errors.append(f"nonzero_freight_cols_when_grid_false:{topo.freight_cols}")
    if topo.has_freight_grid is True and (topo.freight_cols is None or topo.freight_cols < 2):
        errors.append(f"missing_freight_cols_when_grid_true:{topo.freight_cols}")
    if topo.has_freight_grid is True and roles["freight_charges"] == 0:
        errors.append("missing_freight_charges_owner_when_grid_true")

    # Cover obligations
    if topo.page_role == "cover_bl":
        missing_core = [r for r in sorted(CORE_COVER_ROLES) if roles[r] == 0]
        if missing_core:
            errors.append(f"missing_cover_core:{','.join(missing_core)}")
        if roles["cargo_header"] > 1:
            errors.append(f"multiple_cargo_headers:{roles['cargo_header']}")
        if topo.cargo_cols is None or topo.cargo_cols < 2:
            errors.append(f"invalid_cover_cargo_cols:{topo.cargo_cols}")
    elif topo.page_role in ("continuation_rider", "hybrid_rider"):
        if roles["cargo_canvas"] == 0 and roles["container_schedule_band"] == 0:
            errors.append("rider_missing_cargo_or_container_body")
    elif topo.page_role == "legal_terms":
        legal_cnt = sum(
            roles[r] for r in ("legal_prose", "legal_col_1", "legal_col_2", "legal_col_3")
        )
        if legal_cnt == 0:
            errors.append("legal_page_missing_legal_roles")

    # Verify cargo_header attaches directly above cargo_canvas when both exist
    if (
        roles["cargo_header"] == 1
        and roles["cargo_canvas"] == 1
        and not has_attached_cargo_header(topo.tree)
    ):
        errors.append("detached_cargo_header")

    return len(errors) == 0, errors


def has_attached_cargo_header(node: GuillotineNode) -> bool:
    """Return True if `cargo_header` and `cargo_canvas` are adjacent vertical siblings."""
    found = False

    def _subtree_roles(n: GuillotineNode) -> set[str]:
        if n.kind == "spacer":
            return set()
        if n.kind == "leaf":
            return {n.role or ""}
        out: set[str] = set()
        for c in n.children:
            out.update(_subtree_roles(c))
        return out

    def _visit(n: GuillotineNode) -> None:
        nonlocal found
        if found or n.kind in ("leaf", "spacer"):
            return
        if n.kind == "V":
            for i in range(len(n.children) - 1):
                r_cur = _subtree_roles(n.children[i])
                r_nxt = _subtree_roles(n.children[i + 1])
                if "cargo_header" in r_cur and "cargo_canvas" in r_nxt:
                    found = True
                    return
                # Allow a thin spacer between header and body if immediately following
                if (
                    i + 2 < len(n.children)
                    and "cargo_header" in r_cur
                    and n.children[i + 1].kind == "spacer"
                    and "cargo_canvas" in _subtree_roles(n.children[i + 2])
                ):
                    found = True
                    return
        for c in n.children:
            _visit(c)

    _visit(node)
    return found


def canonical_tree_signature(node: GuillotineNode) -> str:
    """Return exact lossless structural string signature for whole-page novelty checks."""
    if node.kind == "spacer":
        return "_"
    if node.kind == "leaf":
        return node.role or OCCUPIED_UNKNOWN_ROLE
    inner = ",".join(canonical_tree_signature(c) for c in node.children)
    return f"{node.kind}({inner})"


def extract_subtree_motifs(node: GuillotineNode, *, min_leaves: int = 5) -> list[str]:
    """Extract canonical signatures of all proper subtrees containing `>= min_leaves` leaves."""
    motifs: list[str] = []

    def _walk(curr: GuillotineNode, is_root: bool) -> tuple[int, str]:
        if curr.kind == "spacer":
            return 0, "_"
        if curr.kind == "leaf":
            return 1, curr.role or OCCUPIED_UNKNOWN_ROLE
        total_leaves = 0
        child_sigs: list[str] = []
        for c in curr.children:
            n_l, s = _walk(c, is_root=False)
            total_leaves += n_l
            child_sigs.append(s)
        sig = f"{curr.kind}({','.join(child_sigs)})"
        if not is_root and total_leaves >= min_leaves:
            motifs.append(sig)
        return total_leaves, sig

    _walk(node, is_root=True)
    return motifs


__all__ = [
    "BOS_ID",
    "CCOL_TOKEN_IDS",
    "CCOL_UNK_ID",
    "CLOSE_ID",
    "DENSITY_BUCKETS",
    "EOS_ID",
    "FCOL_TOKEN_IDS",
    "FCOL_UNK_ID",
    "GENERATION_ROLE_CAPS",
    "HEADER_LEN",
    "ID_TO_LEAF_ROLE",
    "ID_TO_TOKEN",
    "LEAF_ALL_IDS",
    "LEAF_KNOWN_IDS",
    "LEAF_UNK_ID",
    "MAX_BRANCH_CHILDREN",
    "MAX_SEQ_LEN",
    "MAX_TREE_DEPTH",
    "OCCUPIED_UNKNOWN_ROLE",
    "OPEN_H_ID",
    "OPEN_V_ID",
    "PAD_ID",
    "PREFIX_LEN",
    "SPACER_ID",
    "TOKEN_TO_ID",
    "VOCAB",
    "VOCAB_SIZE",
    "CanonicalTreeSyntaxFSM",
    "CountCondition",
    "DecodedTopology",
    "RecordConditions",
    "build_conditioning_prefix",
    "canonical_tree_signature",
    "decode_tokens_to_topology",
    "density_bucket_for_leaf_count",
    "encode_conditioned_record",
    "encode_record_to_tokens",
    "encode_tree_body_tokens",
    "extract_subtree_motifs",
    "has_attached_cargo_header",
    "resolve_count",
    "resolve_record_conditions",
    "validate_generated_topology",
    "verify_syntax_reachability",
]
