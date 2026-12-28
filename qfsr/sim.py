"""Simulators used for verification.

* classical_run: bit-level simulation of logical evaluator ops (X, CX, CCX,
  AND, UNAND).  Every UNAND asserts its precondition t == a*b, which is
  exactly the condition under which measurement-based uncomputation is
  correct; every AND asserts a clean target.
* SparseState: exact simulation of lowered Clifford+T circuits, including
  mid-circuit measurements and classically controlled corrections, on a
  sparse superposition of computational basis states (Python ints as bit
  strings).  Used for full-size coherent oracle checks.
"""
import cmath
import math
import random

from .circuit import lower


def classical_run(ops, bits):
    for op in ops:
        k = op[0]
        if k == "x":
            bits[op[1]] ^= 1
        elif k == "cx":
            bits[op[2]] ^= bits[op[1]]
        elif k == "ccx":
            bits[op[3]] ^= bits[op[1]] & bits[op[2]]
        elif k == "and":
            a, b, t = op[1:4]
            assert bits[t] == 0, ("dirty AND target", op)
            if op[4] is not None:
                assert bits[op[4]] == 0, ("dirty AND auxiliary", op)
            bits[t] = bits[a] & bits[b]
        elif k == "unand":
            a, b, t = op[1:4]
            assert bits[t] == (bits[a] & bits[b]), ("invalid measurement uncompute", op)
            bits[t] = 0
        else:
            raise ValueError(op)
    return bits


W8 = cmath.exp(1j * math.pi / 4)
PH = {"t": W8, "tdg": W8.conjugate(), "s": 1j, "sdg": -1j, "z": -1}
INV_SQRT2 = 1 / math.sqrt(2)


class SparseState:
    def __init__(self, amps, seed=1):
        self.a = dict(amps)
        self.meas = {}
        self.rng = random.Random(seed)
        self.outcomes = []

    def apply(self, g):
        k = g[0]
        a = self.a
        if k == "x":
            m = 1 << g[1]
            self.a = {s ^ m: v for s, v in a.items()}
        elif k == "cx":
            c, t = 1 << g[1], 1 << g[2]
            self.a = {(s ^ t) if s & c else s: v for s, v in a.items()}
        elif k in PH:
            m, ph = 1 << g[1], PH[k]
            for s in a:
                if s & m:
                    a[s] *= ph
        elif k == "h":
            m = 1 << g[1]
            new = {}
            for s, v in a.items():
                v *= INV_SQRT2
                s0, s1 = s & ~m, s | m
                new[s0] = new.get(s0, 0) + v
                new[s1] = new.get(s1, 0) + (-v if s & m else v)
            self.a = {s: v for s, v in new.items() if abs(v) > 1e-12}
        elif k == "measz":
            m = 1 << g[1]
            p1 = sum(abs(v) ** 2 for s, v in a.items() if s & m)
            out = 1 if self.rng.random() < p1 else 0
            keep = {s: v for s, v in a.items() if bool(s & m) == bool(out)}
            nrm = math.sqrt(sum(abs(v) ** 2 for v in keep.values()))
            self.a = {s: v / nrm for s, v in keep.items()}
            self.meas[g[1]] = out
            self.outcomes.append(out)
        elif k == "cz_if":
            x, y, mw = g[1:]
            if self.meas[mw]:
                mm = (1 << x) | (1 << y)
                for s in a:
                    if s & mm == mm:
                        a[s] = -a[s]
        elif k == "x_if":
            q, mw = g[1:]
            if self.meas[mw]:
                m = 1 << q
                self.a = {s ^ m: v for s, v in a.items()}
        else:
            raise ValueError(g)

    def run_ops(self, ops):
        for op in ops:
            for g in lower(op):
                self.apply(g)
