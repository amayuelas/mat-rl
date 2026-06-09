"""Shared Materials Project entries fetch via the native ``mp_api`` client.

``pymatgen.ext.matproj.MPRester.get_entries_in_chemsys`` is broken against
current emmet-core (June 2026): the API returns pydantic ``PotcarSpec``
objects which reach ``MaterialsProject2020Compatibility``'s dict-based
``potcar_spec`` handling and raise ``AttributeError: 'PotcarSpec' object has
no attribute 'get'`` — every hull build / reference fetch fails. The native
``mp_api`` client returns server-side corrected entries and skips the broken
client-side compatibility pass entirely.
"""

from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

# Match the hull definition the rubric thresholds were calibrated against
# (mixed GGA/GGA+U). The client's new default is the joint
# GGA/GGA+U/r2SCAN hull, which shifts e_above_hull values.
THERMO_TYPES = ["GGA_GGA+U"]


def fetch_entries_in_chemsys(elements: list[str]) -> list[Any]:
    """Corrected entries for a chemical system; ``[]`` on any failure."""
    chemsys = sorted({str(el) for el in elements})
    api_key = os.environ.get("MP_API_KEY")
    if not api_key:
        logger.warning("MP_API_KEY unset; thermodynamic references unavailable")
        return []
    try:
        from mp_api.client import MPRester

        with MPRester(api_key, mute_progress_bars=True) as m:
            return m.get_entries_in_chemsys(
                chemsys,
                additional_criteria={"thermo_types": THERMO_TYPES},
            )
    except Exception as e:
        logger.warning("MP entries fetch failed for %s: %s", chemsys, e)
        return []
