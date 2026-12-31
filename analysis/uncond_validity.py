"""Structural and compositional validity of generated structures, as in
CDVAE / PLaID++ Table 1: structural = no two atoms closer than 0.5 A (and cell
volume > 0.1 A^3); compositional = SMACT charge neutrality with the Pauling
electronegativity test (all-metal alloys and elemental solids count as valid).

    PYTHONPATH=<dir with smact> .venv/bin/python analysis/uncond_validity.py results/rl-mt-uncond-10k/structures/genbench_n10000/mt_uncond_generated.csv
"""

import csv
import itertools
import json
import sys
from functools import reduce
from math import gcd

import numpy as np
import smact
from pymatgen.core import Structure
from smact.screening import pauling_test

csv.field_size_limit(10**9)


def smact_valid(symbols, counts):
    if len(set(symbols)) == 1:
        return True
    if all(s in smact.metals for s in symbols):
        return True
    space = smact.element_dictionary(tuple(symbols))
    elems = [space[s] for s in symbols]
    enegs = [e.pauling_eneg for e in elems]
    g = reduce(gcd, counts)
    counts = [c // g for c in counts]
    # Elements with no known oxidation states (e.g. noble gases) cannot balance.
    for ox in itertools.product(*[e.oxidation_states or [] for e in elems]):
        ok = smact.neutral_ratios(ox, stoichs=[(c,) for c in counts], threshold=max(counts))  # SMACT 4: list of ratios
        if ok:
            try:
                if pauling_test(ox, enegs):
                    return True
            except TypeError:
                return True
    return False


def struct_valid(s):
    if s.volume < 0.1:
        return False
    if len(s) == 1:
        return True
    d = s.distance_matrix + np.eye(len(s)) * 10
    return float(d.min()) > 0.5


rows = list(csv.DictReader(open(sys.argv[1])))
n = len(rows)
sv = cv = 0
for r in rows:
    s = Structure.from_dict(json.loads(r["structure"]))
    sv += struct_valid(s)
    comp = s.composition.get_el_amt_dict()
    cv += smact_valid(list(comp), [int(round(v)) for v in comp.values()])
print(json.dumps({"n": n, "structural_validity": round(100 * sv / n, 2), "compositional_validity": round(100 * cv / n, 2)}))
