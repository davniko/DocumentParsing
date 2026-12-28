"""Compositional field ownership under legal and accidental repetitions."""

from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import pytest

from document_ocr.synthesis.flow_v8.compositional import Compositional4BandGenerator
from document_ocr.synthesis.flow_v8.grammar import (
    OCCUPIED_UNKNOWN_ROLE,
    validate_generated_topology,
)
from document_ocr.synthesis.flow_v8.schema import TABLE_SLOTS, GuillotineNode, TableTrackEvidence


def _cover(
    group,
    *,
    top=(),
    route=(),
    footer=(),
    grid=False,
    split="train",
    unverified=None,
):
    leaves = []

    def field(name):
        i = len(leaves)
        tier = "unverified" if name == unverified else "reader_agreed"
        leaves.append(SimpleNamespace(structural_role=name, role_provenance_tier=tier))
        return GuillotineNode(kind="leaf", leaf_idx=i, role=name)

    def row(*names):
        cells = tuple(field(name) for name in names)
        if len(cells) == 1:
            return cells[0]
        return GuillotineNode(kind="H", children=cells, ratios=(1.0,) * len(cells))

    nodes = (
        row("shipper", "consignee", "notify", "bl_number", *top),
        row("vessel_voyage", "port_loading", "port_discharge", *route),
        field("cargo_header"),
        field("cargo_canvas"),
        row("signature", *footer, *(["freight_charges"] if grid else [])),
    )
    return SimpleNamespace(
        staged_role="F",
        assigned_split=split,
        isolation_group_id=group,
        leaves=leaves,
        tree=GuillotineNode(kind="V", children=nodes, ratios=(1.0,) * len(nodes)),
        has_freight_table_v2=grid,
        cargo_table=_table("cargo", exact=4),
        freight_table=_table("freight", exact=3 if grid else 0),
    )


@pytest.mark.parametrize(
    ("role", "second_band"),
    [
        ("booking_ref", "route"),
        ("page_number", "footer"),
        ("carrier_receipt", "footer"),
        ("movement_or_service_type", "route"),
    ],
)
def test_independent_owners_do_not_create_a_new_repeat(role, second_band):
    first = _cover("a", top=(role,))
    second = _cover("b", **{second_band: (role,)})
    generator = Compositional4BandGenerator([first, second])
    counts = {
        generator.sample(has_freight_grid=False, seed=seed).leaf_roles.count(role)
        for seed in range(32)
    }
    assert counts == {0, 1}


def test_cross_band_precedent_is_local_and_preserves_exact_band_positions():
    role = "movement_or_service_type"
    # Uncertainty away from the service fields need not erase their relationship.
    example = _cover(
        "witness",
        top=(OCCUPIED_UNKNOWN_ROLE,),
        route=(role,),
        footer=(role,),
    )
    generator = Compositional4BandGenerator([example])
    assert not generator.top_bank and not generator.footer_nogrid_bank
    counts = Counter({role: 2})
    assert generator._owners_compatible(counts, ((), (role,), (), (role,)))
    assert not generator._owners_compatible(counts, ((role,), (role,), (), ()))
    example.leaves[-1].role_provenance_tier = "unverified"
    generator = Compositional4BandGenerator([example])
    assert not generator._owners_compatible(counts, ((), (role,), (), (role,)))


def test_validation_cannot_license_an_unsupported_join():
    example = _cover("held", top=("booking_ref",), route=("booking_ref",), split="val")
    generator = Compositional4BandGenerator([example])
    assert not generator._owners_compatible(
        Counter(booking_ref=2), (("booking_ref",), ("booking_ref",), (), ())
    )


@pytest.mark.parametrize("grid", [False, True])
def test_source_repeats_and_generic_fields_survive_composition(grid):
    def fields(node):
        if node.kind == "leaf":
            yield node
        for child in node.children:
            yield from fields(child)

    record = _cover(
        "same",
        top=("other_ref_box",),
        footer=("signature", "bl_number", "other_ref_box"),
        grid=grid,
    )
    generator = Compositional4BandGenerator([record])
    args = dict(has_freight_grid=grid, seed=12, require_cross_group=False)
    result = generator.sample(density_bucket="sparse", **args)
    assert validate_generated_topology(result)[0]
    assert [(leaf.leaf_idx, leaf.region_id, leaf.role) for leaf in fields(result.tree)] == [
        (i, f"L{i:02d}", role) for i, role in enumerate(result.leaf_roles)
    ]
    assert result.freight_cols == (3 if grid else 0)
    assert result.leaf_roles.count("signature") == 2
    assert result.leaf_roles.count("bl_number") == 2
    assert result.leaf_roles.count("other_ref_box") == 2
    assert not generator.last_sample_exhausted_density

    # No dense combination exists here. Density relaxation is recorded, field
    # checks stay in force and the next sparse request is still deterministic.
    assert generator.sample(density_bucket="dense", **args) == result
    assert generator.last_sample_exhausted_density
    assert generator.sample(density_bucket="sparse", **args) == result
    assert not generator.last_sample_exhausted_density
    with pytest.raises(ValueError, match="density"):
        generator.sample(density_bucket="unknown", **args)


def test_no_compatible_assembly_fails_after_strict_and_relaxed_draws():
    record = _cover("sole", top=("page_number",), footer=("page_number",), unverified="page_number")
    generator = Compositional4BandGenerator([record])
    with pytest.raises(RuntimeError, match="4 attempts"):
        generator.sample(
            has_freight_grid=False,
            density_bucket="sparse",
            require_cross_group=False,
            max_attempts=4,
        )
    assert generator.last_effective_density is None


def _table(name, *, exact=None, lower=None, agreed=None, proposed=None):
    k = proposed if proposed is not None else (agreed or 0)
    used = tuple(
        i < exact if exact is not None else (True if lower and i < lower else None)
        for i in range(TABLE_SLOTS)
    )
    return TableTrackEvidence(
        name=name,
        owner_header_id="H" if k else None,
        owner_body_id=None,
        owner_x1=None,
        owner_x2=None,
        exact_count=exact,
        lower_bound_count=lower,
        slot_used=used,
        slot_used_mask=tuple(v is not None for v in used),
        x_starts=(None,) * TABLE_SLOTS,
        x_start_mask=(False,) * TABLE_SLOTS,
        first_col_inset_rel=None,
        first_col_inset_mask=False,
        interior_cuts_rel=(None,) * (TABLE_SLOTS - 1),
        interior_cut_mask=(False,) * (TABLE_SLOTS - 1),
        header_dividers=(None,) * (TABLE_SLOTS - 1),
        header_divider_mask=(False,) * (TABLE_SLOTS - 1),
        body_dividers=(None,) * (TABLE_SLOTS - 1),
        body_divider_mask=(False,) * (TABLE_SLOTS - 1),
        gap_intervals=(),
        proposal_x_starts=tuple(i / k for i in range(k)),
        proposal_col_count=k,
        attr_groups_agreed=agreed is not None,
        corroborated_count=agreed,
    )


@pytest.mark.parametrize(
    ("kwargs", "count", "source"),
    [
        ({"exact": 4, "agreed": 4}, 4, "exact"),
        ({"agreed": 4, "lower": 2}, 4, "corroborated"),
        ({"agreed": 4, "lower": 4}, 4, "corroborated"),
        ({"agreed": 4}, 4, "corroborated"),
        ({"proposed": 4, "lower": 2}, 2, "lower_bound"),
        ({"proposed": 4}, 4, "proposal"),
    ],
)
def test_band_counts_match_conditioning_and_preserve_provenance(kwargs, count, source):
    record = _cover("single", grid=True)
    record.cargo_table = _table("cargo", **kwargs)
    record.freight_table = _table("freight", **kwargs)
    generator = Compositional4BandGenerator([record])
    assert generator.cargo_bank[0].cargo_cols_source == source
    assert generator.footer_grid_bank[0].freight_cols_source == source
    topo = generator.sample(has_freight_grid=True, require_cross_group=False)
    assert (topo.cargo_cols, topo.freight_cols) == (count, count)


def test_absent_grid_cannot_admit_a_corroborated_count_or_resurrect_a_proposal():
    record = _cover("single")
    record.freight_table = _table("freight", proposed=4)
    generator = Compositional4BandGenerator([record])
    entry = generator.footer_nogrid_bank[0]
    assert (entry.freight_cols, entry.freight_cols_source) == (0, "absent")
    record.freight_table = _table("freight", agreed=4)
    with pytest.raises(ValueError, match="Absent freight"):
        Compositional4BandGenerator([record])


def test_incompatible_or_unowned_counts_are_ineligible_for_band_sampling():
    track = _table("cargo", agreed=3)
    for conflict in (
        {"owner_header_id": None},
        {"lower_bound_count": 4},
        {"exact_count": 4},
        {"attr_groups_agreed": False},
    ):
        with pytest.raises(ValueError, match="Corroborated"):
            replace(track, **conflict)


def test_observer_distinguishes_unassembled_and_assembled_draws():
    gen = Compositional4BandGenerator([_cover("single")])
    calls = []
    args = dict(
        density_bucket="dense",
        has_freight_grid=False,
        require_cross_group=False,
        max_attempts=4,
        seed=2,
    )
    expected = gen.sample(**args)
    assert gen.sample(**args, observe_draw=lambda *data: calls.append(data)) == expected
    assert calls == [
        (1, None, ["assembly:density_no_footer"]),
        (2, None, ["assembly:density_no_footer"]),
        (3, expected, []),
    ]
    calls.clear()
    args["require_cross_group"] = True
    args["density_bucket"] = "sparse"
    with pytest.raises(RuntimeError, match="4 attempts"):
        gen.sample(**args, observe_draw=lambda *data: calls.append(data))
    assert calls == [(i, None, ["assembly:isolation_group"]) for i in range(1, 5)]


def test_observer_preserves_the_actual_grammar_failure(monkeypatch):
    from document_ocr.synthesis.flow_v8 import compositional

    gen = Compositional4BandGenerator([_cover("single")])
    args = dict(has_freight_grid=False, require_cross_group=False, max_attempts=1)
    expected = gen.sample(**args)
    calls = []
    monkeypatch.setattr(
        compositional,
        "validate_generated_topology",
        lambda *args, **kwargs: (False, ["forced grammar failure"]),
    )
    with pytest.raises(RuntimeError, match="1 attempts"):
        gen.sample(**args, observe_draw=lambda *data: calls.append(data))
    assert calls == [(1, expected, ["forced grammar failure"])]
