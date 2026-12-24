"""Registry captions for R35's heterogeneous party identifier category."""

from __future__ import annotations

import re

# Preserve the four-way caption draw in the HTML renderer. All variants
# name the same registry. The first is also the fixed printable caption.
PARTY_ID_CAPTIONS = ("PARTY ID NO.", "PARTY IDENTIFIER", "PARTY REF. ID", "PARTY ID")
_DUNS = ("DUNS NO.", "DUNS", "DUNS NUMBER", "DUNS NO")
_LEI = ("LEI", "LEI CODE", "LEI NO.", "LEI NUMBER")
BIC_CAPTIONS = ("SWIFT/BIC", "BIC", "SWIFT", "SWIFT CODE")


def other_id_captions(value: str, *, consignee: bool) -> tuple[str, ...]:
    """Recognize only the sampled DUNS, LEI and bank consignee BIC forms.

    These are presentation patterns from r35_scenario_sampler, not checks of
    registry membership. Other party identifiers have no known subtype.
    """
    if re.fullmatch(r"[0-9]{2}-[0-9]{3}-[0-9]{4}", value):
        return _DUNS
    if re.fullmatch(r"[0-9]{4}00[A-Z0-9]{12}[0-9]{2}", value):
        return _LEI
    if consignee and re.fullmatch(r"[A-Z]{6}(?:XX|[A-Z0-9]{2}XXX)", value):
        return BIC_CAPTIONS
    return PARTY_ID_CAPTIONS
