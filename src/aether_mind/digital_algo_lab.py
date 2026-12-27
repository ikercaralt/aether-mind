"""Quine-McCluskey Boolean Minimizer (with don't-cares) -> VHDL-2008 & Empirical Big-O Complexity Estimator."""

from __future__ import annotations
import math
import time
from typing import Callable, Dict, List, Optional, Set, Tuple
import numpy as np


def _combine(a: str, b: str) -> Optional[str]:
    diff = 0
    out = []
    for x, y in zip(a, b):
        if x != y:
            diff += 1
            out.append("-")
            if diff > 1:
                return None
        else:
            out.append(x)
    return "".join(out) if diff == 1 else None


def _covers(pi: str, m: int, n_vars: int) -> bool:
    bits = bin(m)[2:].zfill(n_vars)
    return all(p == "-" or p == b for p, b in zip(pi, bits))


def quine_mccluskey(n_vars: int, minterms: List[int], dont_cares: Optional[List[int]] = None) -> Dict[str, object]:
    dc = set(dont_cares or [])
    req = sorted(set(minterms) - dc)
    if not req:
        return {"sop": "0", "implicants": [], "vhdl": "y <= '0';"}
    all_terms = sorted(set(req) | dc)
    if len(req) == 2 ** n_vars:
        return {"sop": "1", "implicants": ["-" * n_vars], "vhdl": "y <= '1';"}

    groups: List[Set[str]] = [set() for _ in range(n_vars + 1)]
    for t in all_terms:
        b = bin(t)[2:].zfill(n_vars)
        groups[b.count("1")].add(b)

    primes: Set[str] = set()
    cur = groups
    while True:
        nxt: List[Set[str]] = [set() for _ in range(n_vars + 1)]
        used: Set[str] = set()
        for i in range(len(cur) - 1):
            for a in cur[i]:
                for b in cur[i + 1]:
                    c = _combine(a, b)
                    if c is not None:
                        nxt[c.count("1")].add(c)
                        used.add(a); used.add(b)
        for g in cur:
            for term in g:
                if term not in used:
                    primes.add(term)
        if not any(nxt):
            break
        cur = nxt

    cover_map: Dict[str, Set[int]] = {pi: {m for m in req if _covers(pi, m, n_vars)} for pi in sorted(primes)}
    selected: List[str] = []
    uncovered = set(req)

    # Implicantes primos esenciales
    for m in list(uncovered):
        holders = [pi for pi, cov in cover_map.items() if m in cov]
        if len(holders) == 1 and holders[0] not in selected:
            selected.append(holders[0])
            uncovered -= cover_map[holders[0]]

    # Cobertura voraz para restantes
    while uncovered:
        best = max(cover_map.keys(), key=lambda pi: len(cover_map[pi] & uncovered))
        selected.append(best)
        uncovered -= cover_map[best]

    vnames = [chr(65 + i) for i in range(n_vars)]
    sop_parts = []
    vhdl_parts = []
    for pi in selected:
        sp = "".join(vnames[i] if c == "1" else (f"{vnames[i]}'" if c == "0" else "") for i, c in enumerate(pi)) or "1"
        vp = " and ".join((vnames[i].lower() if c == "1" else f"not {vnames[i].lower()}") for i, c in enumerate(pi) if c != "-") or "'1'"
        sop_parts.append(sp)
        vhdl_parts.append(f"({vp})" if " and " in vp else vp)

    ports = "; ".join(f"{v.lower()} : in std_logic" for v in vnames)
    vhdl = (
        "library ieee;\nuse ieee.std_logic_1164.all;\n"
        f"entity qm_logic is\n  port ({ports}; y : out std_logic);\nend entity;\n"
        f"architecture rtl of qm_logic is\nbegin\n  y <= {' or '.join(vhdl_parts)};\nend architecture;\n"
    )
    return {"sop": " + ".join(sop_parts), "implicants": selected, "vhdl": vhdl}


def estimate_big_o(fn: Callable[[int], object], sizes: List[int], repeats: int = 3) -> Dict[str, object]:
    times: List[float] = []
    for n in sizes:
        best = float("inf")
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn(n)
            best = min(best, time.perf_counter() - t0)
        times.append(best)

    ns = np.array(sizes, dtype=np.float64)
    ts = np.array(times, dtype=np.float64)
    basis = {
        "O(1)": np.ones_like(ns),
        "O(log n)": np.log2(np.maximum(ns, 2.0)),
        "O(n)": ns,
        "O(n log n)": ns * np.log2(np.maximum(ns, 2.0)),
        "O(n^2)": ns ** 2,
    }
    ss_tot = float(np.sum((ts - np.mean(ts)) ** 2)) + 1e-18
    scores: Dict[str, float] = {}
    for label, x in basis.items():
        X = np.column_stack([x, np.ones_like(x)])
        coef, *_ = np.linalg.lstsq(X, ts, rcond=None)
        pred = X @ coef
        r2 = 1.0 - float(np.sum((ts - pred) ** 2)) / ss_tot
        scores[label] = round(r2, 4)
    best_cls = max(scores, key=lambda k: scores[k])
    return {"best_class": best_cls, "r2_scores": scores, "sizes": sizes, "times_ms": [round(t * 1000.0, 4) for t in times]}
