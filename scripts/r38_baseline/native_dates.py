"""Role-bound evidence for missed English date surfaces in native donor replays.

Only used after native replay and schema validation. An unheaded duplicate
elsewhere on the page never substitutes for the missing date.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import Any

from document_ocr.synthesis.direct_layout.html_realizer import _MONTH_ABBRS, _MONTH_FULL

_ISSUE = "issueDate"
_BOARD = "shippedOnBoardDate"
_PLACE = "PLACE AND DATE OF ISSUE"
# Role and expected surface of each column in the two observed paired forms.
_LONG = ("DATE ISSUED:", "SHIPPED ON BOARD:")
_SHORT = ("PLACE AND DATE OF BILL(S) ISSUE", "SHIPPED ON BOARD ON")
_SHORT_DATE = re.compile(r"([0-9]{2})-([A-Z]{3})-([0-9]{2})", re.ASCII | re.IGNORECASE)
_LONG_DATE = re.compile(r"([A-Z]+) ([0-9]{2}), ([0-9]{4})", re.ASCII | re.IGNORECASE)


def _parsed(text: str, short: bool) -> str | None:
    """Parse independently of the answer and of the system month-name locale."""
    try:
        if short:
            match = _SHORT_DATE.fullmatch(text)
            if not match:
                return None
            day, month, year = match.groups()
            number = _MONTH_ABBRS.index(month.upper()) + 1
            # Reuse the native template compiler's strptime %y century rule.
            return datetime.strptime(f"{day}-{number}-{year}", "%d-%m-%y").date().isoformat()
        match = _LONG_DATE.fullmatch(text)
        if not match:
            return None
        month, day, year = match.groups()
        return date(int(year), _MONTH_FULL.index(month.upper()) + 1, int(day)).isoformat()
    except ValueError:
        return None


def _combined(regions: list[dict], i: int, target: dict) -> int | None:
    if i + 1 >= len(regions):
        return None
    place = (target.get("placeOfIssue") or {}).get("name")
    if not place:
        return None
    left, top, right, bottom = regions[i]["box"]
    value = regions[i + 1]
    x, y, _, v = value["box"]
    if not (left <= x < right and 0 <= y - bottom <= max(bottom - top, v - y)):
        return None
    prefix, _, stamp = value["text"].strip().rpartition(" ")
    if prefix.rstrip() != place or _parsed(stamp, True) != target[_ISSUE]:
        return None
    return i + 1


def _pair(regions: list[dict], indices: list[int], short: bool, target: dict) -> list[int] | None:
    """Bind the two distinct dates in row order before checking their values.

    Place lines can wrap and push the issue date toward the on-board row.
    The two dates must remain in one column and in their own caption bands.
    """
    a, b = indices
    label_left, t, r, u = regions[a]["box"]
    x, y, w, v = regions[b]["box"]
    if max(label_left, x) >= min(r, w) or u > y:
        return None
    # From the issue caption through one text height below the board caption.
    # Any competing date in these rows rules out the isolated pair proof.
    matches = []
    for j, item in enumerate(regions):
        left, top, _, bottom = item["box"]
        mid = (top + bottom) / 2
        if left < min(r, w) or mid < t or mid > v + (v - y):
            continue
        txt = item["text"].strip()
        if _SHORT_DATE.search(txt) or _LONG_DATE.search(txt):
            matches.append(j)
    if len(matches) != 2:
        return None
    i, j = matches
    if not a < i < b < j:
        return None
    il, it, ir, ib = regions[i]["box"]
    jl, jt, jr, jb = regions[j]["box"]
    if il < r or jl < w or max(il, jl) >= min(ir, jr) or ib > jt:
        return None
    if (it + ib) / 2 >= (y + v) / 2 or min(jb, v) <= max(jt, y):
        return None
    if short:
        # The first date can move down by one extra line for a wrapped place.
        if it - u > max(ib - it, u - t):
            return None
    elif i != a + 1 or j != b + 1 or min(ib, u) <= max(it, t):
        return None
    for pos, key in zip(matches, (_ISSUE, _BOARD), strict=True):
        parsed = _parsed(regions[pos]["text"].strip(), short)
        if parsed is None or parsed != target.get(key):
            return None
    return matches


def review(record: dict[str, Any], path: str) -> dict[str, Any] | None:
    """Return a zero-based cover witness for a missed leaf or no decision."""
    target = record["target"]
    if path not in (_ISSUE, _BOARD) or not target.get(path):
        return None
    regions = record["pages"][0]["regions"]
    recognized = {_PLACE, *_SHORT, *_LONG}
    headings = [
        (i, r["text"].strip().upper())
        for i, r in enumerate(regions)
        if r["text"].strip().upper() in recognized
    ]
    names = tuple(name for _, name in headings)
    indices = [i for i, _ in headings]
    if names == (_PLACE,) and path == _ISSUE:
        i = indices[0]
        j = _combined(regions, i, target)
        if j is None:
            return None
        short = True
    elif names in (_LONG, _SHORT):
        short = names == _SHORT
        values = _pair(regions, indices, short, target)
        if not values:
            return None
        which = 0 if path == _ISSUE else 1
        i, j = indices[which], values[which]
    else:
        return None
    return {
        "rule": "headed_native_date",
        "page": 0,
        "path": path,
        "regions": [i, j],
        "format": "DD-MMM-YY" if short else "MONTH DD, YYYY",
    }


def supports(record: dict[str, Any]) -> bool:
    """Require both date-role witnesses on paired caption forms.

    Single place/date captions occur on many unrelated forms. Their narrow
    evidence rule applies only to candidates missed by the general check.
    """
    headings = {r["text"].strip().upper() for r in record["pages"][0]["regions"]}
    return headings.issuperset(_LONG) or headings.issuperset(_SHORT)
