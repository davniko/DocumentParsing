"""R35 sealing-party captions and owner-neutral shipment declarations."""

from __future__ import annotations

import random

# These are positive witnesses. A/Seal, S/Seal or C/Seal alone cannot identify
# a party under R35 §17.4. Keep the draw counts stable for the rest of the form.
_CAPTIONS = {
    "CARRIER": ("CARRIER SEAL", "Carrier Seal", "LINE SEAL", "Carrier Seal No"),
    "SHIPPER": (
        "SHIPPER SEAL",
        "Shipper Seal",
        "SHIPPER'S SEAL",
        "Shipper Seal No",
        "SHIPPER SEAL NO",
    ),
    "CUSTOMS": ("CUSTOMS SEAL", "Customs Seal"),
    "TERMINAL_OR_AGENT": ("AGENT SEAL", "Agent Seal"),
    "INSPECTION_AGENCY": ("INSPECTION SEAL",),
}
_ROLES = {
    "CARRIER": ("Carrier", "CARRIER"),
    "SHIPPER": ("Shipper", "SHIPPER"),
    "CUSTOMS": ("Customs", "CUSTOMS"),
    "TERMINAL_OR_AGENT": ("Agent",),
}


def owned_caption(party: str, rng: random.Random) -> tuple[str, str, bool]:
    """Return caption, separator and whether to print a preceding seal heading."""
    if party not in _CAPTIONS:
        raise ValueError("Unrecognized R35 sealing party")
    # Short row/column form, e.g. 'Shipper 00123', keeps the role explicit.
    if party in _ROLES and rng.random() < 0.26:
        return rng.choice(_ROLES[party]), " ", rng.random() < 0.30
    caption = rng.choice(_CAPTIONS[party])
    separator = (
        ": "
        if caption in ("Shipper Seal No", "SHIPPER SEAL NO")
        else rng.choice((": ", " : ", ":", "/", " / "))
    )
    return caption, separator, False


def neutral_seal_text(text: str) -> str:
    """Keep randomly sampled headings and particulars independent of seal ownership.

    Only the per-seal caption knows the asserted owner. Replace the declarative
    openings of the phrase bank, preserving unrelated sentences and conditional
    legal text. Sampling first preserves the seeded document layout.
    """
    if text == "ATTACHED LIST OF SHIPPER-SEALED CONTAINERS":
        return "ATTACHED LIST OF CONTAINERS"
    if text.startswith("CONTAINER SEALED BY SHIPPER."):
        return "PARTICULARS DECLARED BY SHIPPER." + text.removeprefix(
            "CONTAINER SEALED BY SHIPPER."
        )
    if text.startswith("SHIPPER'S LOAD, STOW, TALLY AND SEAL."):
        return "SHIPPER'S LOAD, STOW AND TALLY." + text.removeprefix(
            "SHIPPER'S LOAD, STOW, TALLY AND SEAL."
        )
    return text
