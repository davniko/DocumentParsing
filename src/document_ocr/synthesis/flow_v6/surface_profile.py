"""Document-level surface consistency profile for Flow v6.1 Stage 6C rendering.

Real Bills of Lading stay overwhelmingly consistent *within* a single document
(e.g., Real-149 mixes seal prefixes on only `3.3%-7.7%` of multi-seal docs and
mixes same-equipment size/type strings on `12.0%-25.0%`), while varying widely
*across* documents.

`DocSurfaceProfile` samples every repeating surface convention **once per document**
(with small, realistic cross-section overrides when crossing from Page 0 onto a
continuation rider sheet, and per-party phone-label sampling so two phone numbers
inside the same party box never disagree). All canonical vocabulary tables are
reused directly from `html_realizer.py` and `seal_ownership.py` (DRY).
"""

from __future__ import annotations

import html
import random
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from document_ocr.synthesis.direct_layout.html_realizer import (
    _CC_EXTRA_ABBREVS,
    _COUNTRY_NAME_TO_CC,
    _SIZE_TYPE_WEIGHTED_SURFACES,
    _format_hs_surface,
    _format_party_id_line,
    _format_pkg_surface,
    _neutral_seal_prefix,
)
from document_ocr.synthesis.direct_layout.party_identifiers import other_id_captions
from document_ocr.synthesis.direct_layout.seal_ownership import owned_caption

_HTML_TAG_RE = re.compile(r"<[^>]+>")

_UNIT_SURFACES: dict[str, tuple[str, ...]] = {
    "kilogram": ("KGS", "KG", "KGM"),
    "metric_tonne": ("MT", "MTS"),
    "pound": ("LBS", "LB"),
    "cubic_metre": ("CBM", "M3", "MTQ"),
}

_PKG_ABBREV_MAP: dict[str, tuple[str, str]] = {
    "PACKAGE": ("PKG", "PKGS"),
    "PALLET": ("PLT", "PLTS"),
    "CARTON": ("CTN", "CTNS"),
    "PIECE": ("PC", "PCS"),
}

_PKG_FULL_MAP: dict[str, tuple[str, str]] = {
    "PACKAGE": ("PACKAGE", "PACKAGES"),
    "PALLET": ("PALLET", "PALLETS"),
    "CARTON": ("CARTON", "CARTONS"),
    "PIECE": ("PIECE", "PIECES"),
}

_UNPACKAGED_FORMS: tuple[tuple[str, str], ...] = (
    ("UNPACKAGED UNIT", "UNPACKAGED UNITS"),
    ("UNPACKED UNIT", "UNPACKED UNITS"),
    ("UNPACKED", "UNPACKED"),
    ("LOOSE UNIT", "LOOSE UNITS"),
)


def _esc(val: Any) -> str:
    return html.escape(str(val or "").strip(), quote=True)


def _nw(text: str) -> str:
    return f"<span class='v6-nowrap'>{_esc(text)}</span>"


@dataclass(slots=True)
class DocSurfaceProfile:
    """Document-consistent surface formatting profile sampled once per document."""

    # Seals: neutral prefix on P0 vs optional rare cross-section shift on rider
    neutral_seal_prefix_p0: str
    neutral_seal_prefix_rider: str
    dedicated_seal_col_bare: bool
    owned_seal_cache: dict[str, tuple[str, str, bool]] = field(default_factory=dict)

    # Equipment size/type: consistent per `(sizeCategory, typeCategory)` within doc,
    # with optional calibrated cross-section shift (~14%) on rider table
    rider_eq_shift: bool = False
    eq_surface_p0: dict[tuple[str | None, str | None], str] = field(default_factory=dict)
    eq_surface_rider: dict[tuple[str | None, str | None], str] = field(default_factory=dict)

    # Units & numeric formatting
    unit_surfaces: dict[str, str] = field(default_factory=dict)
    measure_decimals: int = 2
    qty_thousands_comma: bool = False

    # Contact & party labels (doc-wide email/attn, per-party phone with 55% doc sharing)
    doc_tel_lbl: str = "TEL:"
    share_tel_across_parties: bool = True
    party_tel_lbls: dict[str, str] = field(default_factory=dict)
    doc_email_lbl: str = "EMAIL:"
    doc_attn_lbl: str = "ATTN:"

    # Country & package conventions
    country_mode: str = "upper"  # "upper" | "abbrev" | "title"
    country_abbrev_cache: dict[str, str] = field(default_factory=dict)
    pkg_abbreviated: bool = False
    unpackaged_form: tuple[str, str] = ("UNPACKAGED UNIT", "UNPACKAGED UNITS")

    # HS codes & party identifiers
    hs_lbl: str = "HS CODE:"
    hs_style: str = "plain"
    hs_inline_multi: bool = True
    party_id_caption_cache: dict[tuple[str, str, str, str], str] = field(default_factory=dict)

    # Internal seeded RNG strictly for deterministic first-time cache population per key
    _cache_rng: random.Random = field(default_factory=lambda: random.Random(0), repr=False)

    @classmethod
    def sample(cls, rng: random.Random) -> DocSurfaceProfile:
        """Sample a complete, realistic document-level surface profile from `rng`."""
        p0_seal = _neutral_seal_prefix(rng, allow_bare=True)
        # Real-149 mixes seal prefix styles on only ~3.3%-7.7% of multi-seal docs
        rider_seal = _neutral_seal_prefix(rng, allow_bare=True) if rng.random() < 0.06 else p0_seal
        # Dedicated SEAL NO. columns in real B/Ls print bare IDs ~86% of the time
        dedicated_seal_bare = rng.random() < 0.86

        # Real-149 mixes same-equipment size/type on ~12%-25% (mainly P0 prose vs rider table code)
        rider_eq_shift = rng.random() < 0.14

        units = {k: rng.choice(opts) for k, opts in _UNIT_SURFACES.items()}
        measure_decimals = 3 if rng.random() < 0.42 else 2
        qty_comma = rng.random() < 0.42

        doc_tel = rng.choice(("TEL:", "PHONE:", "PH:", "T:"))
        # Real-149 mixes phone labels across different parties on ~55% of docs, never within 1 party
        share_tel = rng.random() < 0.45
        doc_email = rng.choice(("EMAIL:", "E-MAIL:", "MAIL:"))
        doc_attn = rng.choice(("ATTN:", "CONTACT:", "PIC:"))

        country_mode = rng.choices(("upper", "abbrev", "title"), weights=(0.54, 0.30, 0.16), k=1)[0]
        pkg_abbrev = rng.random() < 0.34
        unpackaged_form = rng.choice(_UNPACKAGED_FORMS)

        hs_lbl = rng.choice(("HS CODE:", "H.S. CODE:", "H.S.CODE:", "HS:", "HS NO:"))
        hs_style = rng.choices(("plain", "dotted", "spaced"), weights=(0.68, 0.24, 0.08), k=1)[0]
        hs_inline_multi = rng.random() < 0.78

        return cls(
            neutral_seal_prefix_p0=p0_seal,
            neutral_seal_prefix_rider=rider_seal,
            dedicated_seal_col_bare=dedicated_seal_bare,
            rider_eq_shift=rider_eq_shift,
            unit_surfaces=units,
            measure_decimals=measure_decimals,
            qty_thousands_comma=qty_comma,
            doc_tel_lbl=doc_tel,
            share_tel_across_parties=share_tel,
            doc_email_lbl=doc_email,
            doc_attn_lbl=doc_attn,
            country_mode=country_mode,
            pkg_abbreviated=pkg_abbrev,
            unpackaged_form=unpackaged_form,
            hs_lbl=hs_lbl,
            hs_style=hs_style,
            hs_inline_multi=hs_inline_multi,
            _cache_rng=random.Random(rng.randint(0, 2**31 - 1)),
        )

    def format_seal_html(
        self,
        seal: Mapping[str, Any],
        *,
        on_rider: bool = False,
        in_dedicated_col: bool = False,
    ) -> str:
        """Format a seal number consistently across the document (with nowrap atomic ID)."""
        num = str(seal["sealNumber"]).strip()
        sp = seal.get("sealingParty")
        if sp is not None:
            sp_key = str(sp)
            if sp_key not in self.owned_seal_cache:
                self.owned_seal_cache[sp_key] = owned_caption(sp_key, self._cache_rng)
            cap, sep, heading = self.owned_seal_cache[sp_key]
            prefix = "Seal Number:<br/>" if heading else ""
            return f"{prefix}{_nw(cap)}{_esc(sep)}{_nw(num)}"
        if in_dedicated_col and self.dedicated_seal_col_bare:
            return _nw(num)
        pfx = self.neutral_seal_prefix_rider if on_rider else self.neutral_seal_prefix_p0
        return f"{pfx}{_nw(num)}"

    def format_seal_plain(
        self,
        seal: Mapping[str, Any],
        *,
        on_rider: bool = False,
        in_dedicated_col: bool = False,
    ) -> str:
        """Format a seal number consistently across the document as plain text."""
        num = str(seal["sealNumber"]).strip()
        sp = seal.get("sealingParty")
        if sp is not None:
            sp_key = str(sp)
            if sp_key not in self.owned_seal_cache:
                self.owned_seal_cache[sp_key] = owned_caption(sp_key, self._cache_rng)
            cap, sep, _heading = self.owned_seal_cache[sp_key]
            return f"{cap}{sep}{num}"
        if in_dedicated_col and self.dedicated_seal_col_bare:
            return num
        pfx = _HTML_TAG_RE.sub("", self.neutral_seal_prefix_rider if on_rider else self.neutral_seal_prefix_p0)
        return f"{pfx}{num}"

    def format_eq_size_type(self, ctr: Mapping[str, Any], *, on_rider: bool = False) -> str:
        """Format container size/type consistently for identical equipment categories."""
        sz = ctr.get("sizeCategory")
        tp = ctr.get("typeCategory")
        if sz is None and tp is None:
            return str(ctr["typeDescription"]) if ctr.get("typeDescription") else ""
        key = (str(sz) if sz is not None else None, str(tp) if tp is not None else None)
        cache = self.eq_surface_rider if (on_rider and self.rider_eq_shift) else self.eq_surface_p0
        if key not in cache:
            if key in _SIZE_TYPE_WEIGHTED_SURFACES:
                weighted = _SIZE_TYPE_WEIGHTED_SURFACES[key]
                cache[key] = self._cache_rng.choices(
                    [s for s, _ in weighted], weights=[w for _, w in weighted], k=1
                )[0]
            elif ctr.get("typeDescription"):
                cache[key] = str(ctr["typeDescription"])
            else:
                cache[key] = "40'HC"
        return cache[key]

    def format_measure(self, measure: Mapping[str, Any] | None) -> str:
        """Format weight/volume consistently with the document's unit & decimal convention."""
        if not isinstance(measure, Mapping) or measure.get("value") is None:
            return ""
        val = measure["value"]
        ur = str(measure.get("unit") or "").strip()
        ur_low = ur.lower()
        unit_s = self.unit_surfaces.get(ur_low, ur or "KGS")
        if isinstance(val, (int, float)) and ur_low in self.unit_surfaces:
            fval = float(val)
            # Never round away a non-zero 3rd decimal digit (e.g. `7.938 CBM`)
            if abs(fval - round(fval, 2)) > 1e-6:
                val_s = f"{fval:,.3f}"
            else:
                val_s = f"{fval:,.{self.measure_decimals}f}"
        else:
            val_s = str(val)
        return f"{val_s} {unit_s}".strip()

    def tel_label_for_party(self, party_role: str) -> str:
        """Return a consistent phone label within a party box (optional cross-party variety)."""
        if self.share_tel_across_parties:
            return self.doc_tel_lbl
        if party_role not in self.party_tel_lbls:
            self.party_tel_lbls[party_role] = self._cache_rng.choice(("TEL:", "PHONE:", "PH:", "T:"))
        return self.party_tel_lbls[party_role]

    def format_country(self, country: str, port_name: str = "") -> str:
        """Format printed country surface consistently across all locations in the document."""
        cty_u = country.strip().upper()
        if not cty_u:
            return ""
        cc = _COUNTRY_NAME_TO_CC.get(cty_u, "")
        abbrevs: tuple[str, ...] = _CC_EXTRA_ABBREVS.get(cc, (cc,) if cc else ())
        port_is_mixed = bool(port_name and port_name != port_name.upper())
        if self.country_mode == "abbrev" and abbrevs:
            if cty_u not in self.country_abbrev_cache:
                self.country_abbrev_cache[cty_u] = self._cache_rng.choice(abbrevs)
            return self.country_abbrev_cache[cty_u]
        if self.country_mode == "title" or port_is_mixed:
            return cty_u.title()
        return cty_u

    def format_location(self, loc: Mapping[str, Any] | None) -> str:
        """Format a port/place object consistently using the document's country convention."""
        if not isinstance(loc, Mapping):
            return ""
        nm = str(loc.get("name") or "").strip()
        cty = str(loc.get("country") or "").strip()
        if nm and cty:
            c_surf = self.format_country(cty, nm)
            return f"{nm}, {c_surf}" if c_surf.upper() not in nm.upper() else nm
        return nm or cty

    def format_package_surface(self, pkg: Mapping[str, Any]) -> str:
        """Format a 3-axis R35 package entry consistently across the document."""
        fam = str(pkg.get("packageFamily") or "")
        qty = pkg.get("packageQuantity")
        plural = qty is None or qty != 1
        alias: str | None = None
        if fam in _PKG_ABBREV_MAP:
            pair = _PKG_ABBREV_MAP[fam] if self.pkg_abbreviated else _PKG_FULL_MAP[fam]
            alias = pair[1] if plural else pair[0]
        elif fam == "UNPACKAGED":
            alias = self.unpackaged_form[1] if plural else self.unpackaged_form[0]

        # Deterministic formatting via fixed-seed RNG (comma style controlled explicitly below)
        _, verb = _format_pkg_surface(pkg, random.Random(0), surface_alias=alias)
        if isinstance(qty, int) and qty >= 1000:
            plain_q = str(qty)
            comma_q = f"{qty:,}"
            if self.qty_thousands_comma and verb.startswith(plain_q + " "):
                verb = comma_q + verb[len(plain_q) :]
            elif (not self.qty_thousands_comma) and verb.startswith(comma_q + " "):
                verb = plain_q + verb[len(comma_q) :]
        return verb.strip()

    def format_hs_code(self, code: str) -> str:
        """Format an HS code using the document's canonical HS style."""
        return _format_hs_surface(code, style=self.hs_style)

    def format_party_id_line(
        self,
        pid: Mapping[str, Any],
        country: str,
        role_prefix: str,
        *,
        role_key: str = "",
    ) -> str:
        """Format a typed party identifier with consistent caption choice per `(role, country, type)`."""
        id_type = str(pid.get("identifierType") or "")
        val = str(pid.get("value") or "").strip()
        sub_sig = (
            str(other_id_captions(val, consignee=(role_key == "consignee"))[0])
            if id_type == "OTHER_PARTY_IDENTIFIER"
            else ""
        )
        ckey = (
            role_key.lower().strip(),
            country.upper().strip(),
            f"{id_type}:{sub_sig}",
            role_prefix.upper().strip(),
        )
        if ckey not in self.party_id_caption_cache:
            # Sample once via canonical `_format_party_id_line` and store template with `{VAL}`
            sample_line = _format_party_id_line(
                pid, country, role_prefix, self._cache_rng, role_key=role_key
            )
            if val and val in sample_line:
                self.party_id_caption_cache[ckey] = sample_line.replace(val, "{VAL}", 1)
            else:
                return sample_line
        return self.party_id_caption_cache[ckey].replace("{VAL}", val)
