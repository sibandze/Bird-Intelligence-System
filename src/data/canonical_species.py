# src/data/canonical_species.py
"""Taxonomy canonicalization for bird species labels.

xeno-canto and similar sources annotate subspecies with trinomials
(e.g. ``Crypturellus erythropus idoneus``) and various noise tokens
(``ss``, ``ssp``, ``(?)``, ``(ssp assumed from location)``). Models
should train against species-level labels, so this module collapses
every raw annotation to its ``Genus species`` binomial.

Public API:
    canonical_species(name) -> str

The function is pure and deterministic. The dataset layer
(``src/data/datasets/*``) uses it to build the label map from the
``data.raw_label_column`` column, and the experiment runner uses it to
canonicalize the DataFrame before splitting or distilling.
"""

import re
from typing import Any, Optional

# Compiled at module import — applied per-row during dataset construction.
_PARENTHETICAL_RE = re.compile(r"\([^)]*\)")
_WHITESPACE_RE = re.compile(r"\s+")

# Subspecies markers that can appear *between* the genus and species
# token. In practice xeno-canto always places these at index >= 2 (e.g.
# ``Genus species ss subspecies``), which the truncation-to-two-tokens
# step below handles by itself. The set only fires for the less common
# ``Genus ss species`` form, which truncation alone would mangle to
# ``"Genus ss"``. Kept as a defensive branch so future annotation
# sources don't silently produce wrong labels.
_SUBSPECIES_TOKENS = frozenset({"ss", "ssp"})


def _clean(name: str) -> str:
    """Strip parentheses, question marks, and collapse whitespace."""
    s = _PARENTHETICAL_RE.sub(" ", name)
    s = s.replace("?", " ")
    s = _WHITESPACE_RE.sub(" ", s).strip()
    return s


def canonical_species(name: Any) -> Optional[str]:
    """Collapse a species or subspecies label to its ``Genus species`` form.

    The transformation is:
      1. Remove parenthetical notes: ``(ssp assumed from location)``,
         ``(?)``, etc.
      2. Remove question marks and normalize whitespace.
      3. Keep only the first two tokens — ``Genus species``.

    Args:
        name: A raw annotation string. ``None`` and ``NaN`` are passed
            through unchanged so the function is safe inside
            ``pd.Series.apply``. Other non-string values raise
            ``TypeError``.

    Returns:
        The canonical binomial. ``None`` in -> ``None`` out. ``NaN``
        in -> ``NaN`` out. Empty or whitespace-only strings return
        ``""``. Single-token inputs return that token unchanged.

    Examples:
        >>> canonical_species("Crypturellus erythropus erythropus")
        'Crypturellus erythropus'
        >>> canonical_species("Crypturellus erythropus idoneus")
        'Crypturellus erythropus'
        >>> canonical_species("Crypturellus soui ss modestus")
        'Crypturellus soui'
        >>> canonical_species("Eudromia elegans patagonica?")
        'Eudromia elegans'
        >>> canonical_species("Nothura maculosa annectens (?)")
        'Nothura maculosa'
        >>> canonical_species("Crypturellus obsoletus obsoletus (ssp assumed from location)")
        'Crypturellus obsoletus'
        >>> canonical_species("Tinamus major")
        'Tinamus major'
        >>> canonical_species(None) is None
        True
    """
    # Null pass-through for pandas interop. ``name != name`` is True only
    # for NaN (works for float('nan') and np.nan without importing either).
    if name is None:
        return None
    if isinstance(name, float) and name != name:
        return name

    if not isinstance(name, str):
        raise TypeError(
            f"canonical_species expects str, None, or NaN; "
            f"got {type(name).__name__}"
        )

    s = _clean(name)
    if not s:
        return ""

    parts = s.split()

    # Single-token inputs (usually malformed) pass through unchanged.
    if len(parts) < 2:
        return parts[0]

    # Fires only for ``Genus ss|ssp species``. For the common xeno-canto
    # form ``Genus species ss|ssp subspecies``, the marker is at index 2
    # and the truncation below already drops it, so this branch is a
    # no-op on real data.
    if parts[1].lower() in _SUBSPECIES_TOKENS:
        parts = [parts[0]] + parts[2:]

    if len(parts) < 2:
        return parts[0]

    return f"{parts[0]} {parts[1]}"
