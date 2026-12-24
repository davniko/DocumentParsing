"""Contract checks for the ordinary, local company generator."""

from __future__ import annotations

import random
import re
from collections import Counter
from functools import partial

import pytest

from document_ocr.synthesis.direct_layout.open_vocab_entities import (
    TRADING_COUNTRY_NAMES,
    sample_open_vocab_company,
)
from document_ocr.synthesis.direct_layout.party_language import company_name


@pytest.mark.parametrize("cc", sorted(TRADING_COUNTRY_NAMES))
def test_office_style_does_not_change_later_shipment_draws(cc: str) -> None:
    cities = {cc: ["PORT AMBER", "FIR BAY"]}
    plain_rng = random.Random(cc)
    office_rng = random.Random(cc)
    for i in range(32):
        with_country = bool(i % 2)
        draw = partial(
            sample_open_vocab_company,
            cc,
            cities_by_cc=cities,
            include_cty_prob=float(with_country),
            mixed_case_name=bool(i % 3),
            mixed_case_addr=bool(i % 5),
        )
        firm = draw(plain_rng)
        office = draw(office_rng, logistics=True)
        assert plain_rng.getstate() == office_rng.getstate()
        for prop in ("city", "country", "country_code", "phone", "phone2", "fax", "contact_name"):
            assert firm[prop] == office[prop]
        for co in (firm, office):
            assert co["country_printed_in_addr"] is with_country
            assert co["country_code"] == cc
            assert co["country"] == TRADING_COUNTRY_NAMES[cc]
            assert co["city"] in co["address_line"].upper()
            assert co["email"].lower() != co["email2"].lower()
            assert co["email2"].split("@")[1].lower() == co["website"].removeprefix("www.")
            for key in ("email", "email2"):
                assert re.fullmatch(
                    r"[a-z0-9]+(?:\.[a-z0-9]+)*@[a-z0-9]+(?:\.[a-z]+)+", co[key].lower()
                )
                assert co[key].lower().split("@")[0] not in ("mr", "ms", "dr")


def test_company_surface_uses_branch_and_legal_form_once() -> None:
    assert (
        company_name(
            "AMBER QUAY",
            "FREIGHT",
            "LTD",
            "AMBER",
            middle_east=False,
            logistics=True,
            style=0.4,
        )
        == "QUAY FREIGHT (AMBER)"
    )
    assert (
        company_name(
            "AMBER",
            "FREIGHT",
            "LTD",
            "AMBER",
            middle_east=False,
            logistics=True,
            style=0.1,
        )
        == "AMBER LTD"
    )
    assert (
        company_name(
            "QUAY",
            "TOOLS",
            "TBK",
            "AMBER",
            middle_east=False,
            logistics=False,
            style=0.75,
        )
        == "PT QUAY TOOLS TBK"
    )
    assert (
        company_name(
            "QUAY",
            "TOOLS",
            "LLC",
            "AMBER",
            middle_east=True,
            logistics=False,
            style=0.25,
        )
        == "QUAY FOR TOOLS"
    )


def test_party_variety_includes_contrasting_boundaries_and_office_terms() -> None:
    # Wide bounds exercise both tails without imposing a country distribution.
    cities = {"AE": ["PORT AMBER"], "CN": ["FIR BAY"]}
    rng = random.Random(8491)
    names = set()
    counts: Counter[str] = Counter()
    for i in range(1000):
        office = i % 2 == 0
        company = sample_open_vocab_company(
            "AE" if i % 4 < 2 else "CN", rng, cities_by_cc=cities, logistics=office
        )
        name = company["name"]
        names.add(name)
        address = company["address_line"]
        counts["short"] += len(name) < 17
        counts["long"] += len(name) >= 42
        counts["letter"] += not any(c.isdigit() for c in address)
        counts["number"] += address[0].isdigit()
        counts["personal"] += "." in company["email"].split("@")[0]
        if re.search("LOGISTIC|SHIPPING|TRANSPORT|CARGO|FREIGHT|MARITIME", name):
            counts["office" if office else "trade"] += 1
    assert len(names) > 900
    assert counts["short"] > 50 and counts["long"] > 50
    assert counts["letter"] > 30 and counts["number"] > 150
    assert counts["personal"] > 150
    assert counts["office"] > 200 > counts["trade"]
