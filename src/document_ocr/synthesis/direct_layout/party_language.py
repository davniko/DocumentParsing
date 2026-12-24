"""Surface forms for independent commercial parties and freight offices.

Draws for identity, address and contacts are kept separate. The same firm may
then be used in several roles without independently inventing its details again.
Only constructed words and the caller's public locality vocabulary are used.
"""

from __future__ import annotations

import random

# Keep both sectors' vocabulary draws interchangeable in the scenario RNG.
# A freight office may trade under a neutral brand as well as a service name.
OFFICE_SERVICES = (
    "FREIGHT",
    "LOGISTICS",
    "SHIPPING",
    "TRANSPORT",
    "CARGO",
    "MARITIME",
    "FREIGHT FORWARDING",
    "MARINE SERVICES",
    "TRANSPORT SERVICES",
    "SHIPPING SERVICES",
    "CARGO SERVICES",
    "SHIPPING AGENCIES",
    "AIR AND SEA FREIGHT",
    "OCEAN LOGISTICS",
    "CARGO SYSTEMS",
    "MARITIME SERVICES",
    "FREIGHT SYSTEMS",
    "SHIPPING LINES",
    "CONTAINER LINES",
    "AIR CARGO",
    "SHIP BROKERS",
    "FREIGHT MANAGEMENT",
    "SUPPLY CHAIN",
    "SEA TRANSPORT",
    "SHIPPING AGENCY",
    "LOGISTICS SERVICES",
    "MARITIME AGENCIES",
    "LOGISTICS GROUP",
    "CONTAINER TRANSPORT",
    "TRANSIT",
    "FREIGHT SOLUTIONS",
    "SHIPPING GROUP",
    "PORT SERVICES",
    "OCEAN FREIGHT",
    "TRANSPORTATION",
    "SHIP AGENCY",
    "FREIGHT AGENCY",
    "FREIGHT SERVICES",
    "AIR & SEA LOGISTICS",
    "FORWARDERS",
    "TRANSIT SERVICES",
    "CARGO HANDLING",
    "FREIGHT NETWORK",
    "SHIPPING AND TRANSPORT",
    "EXPRESS",
    "CUSTOMS SERVICES",
    "CONSOLIDATORS",
    "MARINE AGENCIES",
    "CONTAINER SERVICES",
    "DISTRIBUTION",
    "MARITIME TRANSPORT",
    "TRANSPORT GROUP",
    "LOGISTICS NETWORK",
    "FREIGHT LINES",
)


def _legal_name(stem: str, suffix: str) -> str:
    if suffix == "PT":
        return f"PT {stem}"
    if suffix == "TBK":
        return f"PT {stem} TBK"
    return f"{stem} {suffix}"


def company_name(
    brand: str,
    trade: str,
    suffix: str,
    city: str,
    *,
    middle_east: bool,
    logistics: bool,
    style: float,
) -> str:
    """Compose the trading name from an independent choice of service and form."""
    # Keep a complete brand and avoid joining repeated words at the boundary.
    if brand.split()[-1] == trade.split()[0]:
        trade = trade.partition(" ")[2] or "GROUP"
    # Use the city once when the name includes a branch qualifier.
    branch = brand.removeprefix(city + " ")
    location = f"{branch} {trade} ({city})" if branch != city else f"{brand} {trade}"
    if style < 0.025 or brand == city:
        return _legal_name(brand, suffix)

    # The historical training bills have both very short names and names
    # which continue after a complete-looking brand or line of business.
    if logistics:
        if style < 0.15:
            return brand
        if style < 0.32:
            return _legal_name(f"{brand} {trade}", suffix)
        if style < 0.52:
            return location
        if style < 0.64:
            return f"{brand} FOR {trade}"
        if style < 0.78:
            return _legal_name(f"{brand} INTERNATIONAL {trade}", suffix)
        return f"{brand} {trade}"
    if middle_east:
        if style < 0.10:
            return brand
        if style < 0.28:
            return f"{brand} FOR {trade}"
        if style < 0.37:
            return f"{brand} {trade} FOR INTERNATIONAL TRADE"
        if style < 0.46:
            return f"{brand} {trade} FOR IMPORT AND DISTRIBUTION"
        if style < 0.56:
            return f"{brand} {trade}"
        if style < 0.65:
            return _legal_name(brand, suffix)
        if style < 0.76:
            return f"{brand} {trade} ({suffix})" if suffix not in ("PT", "TBK") else location
    else:
        if style < 0.20:
            return _legal_name(brand, suffix)
        if style < 0.31:
            return f"{brand} {trade}"
        if style < 0.38:
            return _legal_name(f"{brand} INTERNATIONAL {trade}", suffix)
        if style < 0.48:
            return f"{brand} {trade} ({suffix})" if suffix not in ("PT", "TBK") else location
    if style > 0.90:
        return location
    return _legal_name(f"{brand} {trade}", suffix)


def street_line(
    rng: random.Random,
    *,
    noun: str,
    kind: str,
    number: int,
    style: float,
    landmark: bool,
) -> str:
    """Format the street or commercial estate before appending the locality."""
    # A range, a subunit and a single building number are different boundaries
    # for the name above. Keep the numbers on the owned side of that boundary.
    if style < 0.13:
        house = f"{number}-{number + 2}"
    elif style < 0.20:
        house = f"{number // 10 + 1}/{number % 10 + 1}"
    else:
        house = str(number)

    estate = kind in (
        "FREE ZONE",
        "INDUSTRIAL AREA",
        "INDUSTRIAL PARK",
        "INDUSTRIAL ZONE",
        "HIGH-TECH ZONE",
        "DEVELOPMENT ZONE",
        "BUSINESS BAY",
        "INVESTMENT PARK",
        "ORGANIZE SANAYI BOLGESI",
        "POLIGONO INDUSTRIAL",
        "PARQUE INDUSTRIAL",
        "ZONA INDUSTRIALE",
    )
    if noun in kind.split():
        noun = "WEST"
    if estate:
        use_plot = rng.random() < 0.45
        if use_plot:
            house = str(rng.randint(1, 180))
        if landmark:
            return f"{noun} {kind}"
        if use_plot and style < 0.52:
            return f"{noun} {kind}, PLOT {house}"
        return f"{house} {noun} RD., {kind}"
    if kind in (
        "VIA",
        "VIALE",
        "CORSO",
        "RUE",
        "AVENUE",
        "BOULEVARD",
        "CALLE",
        "AVENIDA",
        "RUA",
        "AV.",
    ):
        street = f"{kind} {noun}"
        return street if landmark else f"{street} {house}"
    if kind in ("STRASSE", "ALLEE", "WEG", "RING", "STRAAT", "LAAN", "KADE", "DAMM", "PLATZ"):
        street = noun + kind
        return street if landmark else f"{street} {house}"
    if landmark:
        return f"{noun} {kind}"
    if kind in ("CADDESI", "SOKAK", "BULVARI") or style > 0.86:
        return f"{noun} {kind} NO. {house}"
    return f"{house} {noun} {kind}"


def address_start(
    street: str,
    unit: str,
    district: str,
    *,
    style: float,
    logistics: bool,
) -> list[str]:
    """Print unit and district either side of the street, as complete phrases."""
    if not unit:
        return [street]
    if style < (0.10 if logistics else 0.17):
        return [unit, street, district] if district else [unit, street]
    if district and style > 0.73:
        return [district, street, unit]
    return [street, unit, district] if district else [street, unit]


def email_local_parts(
    rng: random.Random, roles: tuple[str, ...], first: str, last: str
) -> tuple[str, str, bool]:
    """Use a person's names, never a courtesy title, in a personal mailbox."""
    style = rng.random()
    primary = rng.choice(roles) if style < 0.72 else first.lower()
    lowercase = rng.random() < 0.55
    secondary = rng.choice([role for role in roles if role != primary])
    if style > 0.90:
        return primary, secondary, lowercase
    if style >= 0.72:
        primary += "." + last.lower().replace(" ", "")
    elif style < 0.35:
        primary += "." + first.lower()
    return primary, secondary, lowercase
