"""Individual changes to the projected learning record, never to its parents."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Claim:
    path: tuple[str, ...]
    value: str | float | bool | None
    rule: str
    witness: dict
