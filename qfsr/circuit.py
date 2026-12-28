"""Logical operations, their Clifford+T lowering, and resource metrics.

Logical operations (tuples):
    ('x', q) ('h', q) ('z', q) ('cx', c, t) ('cz', a, b)
    ('ccx', a, b, t)            exact Toffoli, 7 T, arbitrary target
    ('and', a, b, t, u)         t <- a*b, t must be |0>; u is a clean auxiliary
                                (u = None selects the auxiliary-free variant)
    ('unand', a, b, t, u)       measurement-based uncomputation of an AND
                                (precondition t == a*b); zero T gates
    ('raw', [lowered gates])    pre-lowered block (e.g. Qiskit synthesis)

Lowered (Clifford+T plus measurement) gates:
    ('h',q) ('x',q) ('z',q) ('s',q) ('sdg',q) ('t',q) ('tdg',q) ('cx',c,t)
    ('measz', q)                computational-basis measurement
    ('cz_if', a, b, m)          CZ(a,b) if the last outcome on wire m was 1
    ('x_if', q, m)              X(q) if the last outcome on wire m was 1
"""
from collections import defaultdict

T_GATES = ("t", "tdg")


def lower_and2(a, b, t):
    """Logical AND, no auxiliary, 4 T gates, T-depth 2."""
    return [("h", t), ("cx", t, a), ("cx", t, b),
            ("t", t), ("tdg", a), ("tdg", b),
            ("cx", a, t), ("cx", b, t), ("t", t), ("cx", b, t), ("cx", a, t),
            ("cx", t, b), ("cx", t, a), ("h", t), ("s", t)]


def lower_and1(a, b, t, u):
    """Logical AND with one clean auxiliary, 4 T gates, T-depth 1."""
    return [("h", t), ("cx", t, a), ("cx", t, b), ("cx", a, u), ("cx", b, u), ("cx", t, u),
            ("t", t), ("tdg", a), ("tdg", b), ("t", u),
            ("cx", t, u), ("cx", b, u), ("cx", a, u), ("cx", t, b), ("cx", t, a),
            ("h", t), ("s", t)]


def lower_unand(a, b, t):
    """Gidney's measurement-based uncomputation of t = a*b."""
    return [("h", t), ("measz", t), ("cz_if", a, b, t), ("x_if", t, t)]


def lower_ccx(a, b, t):
    """Standard 7-T Toffoli (the decomposition used by Qiskit's CCXGate)."""
    return [("h", t), ("cx", b, t), ("tdg", t), ("cx", a, t), ("t", t), ("cx", b, t),
            ("tdg", t), ("cx", a, t), ("t", b), ("t", t), ("h", t), ("cx", a, b),
            ("t", a), ("tdg", b), ("cx", a, b)]


def lower(op):
    k = op[0]
    if k in ("x", "h", "z"):
        return [op]
    if k == "cx":
        return [op]
    if k == "cz":
        return [("h", op[2]), ("cx", op[1], op[2]), ("h", op[2])]
    if k == "ccx":
        return lower_ccx(*op[1:4])
    if k == "and":
        a, b, t, u = op[1:5]
        return lower_and2(a, b, t) if u is None else lower_and1(a, b, t, u)
    if k == "unand":
        return lower_unand(*op[1:4])
    if k == "raw":
        return op[1]
    raise ValueError(op)


def invert(op):
    """Inverse of a logical operation (used to build the inverse evaluator)."""
    k = op[0]
    if k in ("x", "h", "z", "cx", "cz", "ccx"):
        return op
    if k == "and":
        return ("unand",) + op[1:]
    if k == "unand":
        return ("and",) + op[1:]
    raise ValueError(op)


class Metrics:
    """Streaming gate counts, T-depth, full depth and width.

    T-depth follows a dependency model: every gate on a
    wire set S starts after the latest gate on S; T/T^dagger gates have weight
    one and every other gate weight zero.  Full depth gives every gate
    (including measurements and classically controlled gates) weight one.
    Classically controlled gates are counted as if always applied, with
    CZ = H.CX.H, so that all counts refer to the basis {H,S,S^dg,T,T^dg,X,Z,CX}.
    """

    def __init__(self, meas_latency=1):
        # Full-depth weight of a measurement together with the classical
        # feed-forward to the gates it controls.  Classically controlled gates
        # list the measured wire among their dependencies, so they start only
        # after that measurement (and its latency) has completed.
        self.meas_latency = meas_latency
        self.counts = defaultdict(int)
        self.td = defaultdict(int)
        self.dp = defaultdict(int)
        self.wires = set()

    def _dep(self, qs, is_t, w=1):
        d = max(self.td[q] for q in qs)
        nd = d + 1 if is_t else d
        e = max(self.dp[q] for q in qs) + w
        for q in qs:
            self.td[q] = nd
            self.dp[q] = e

    def add(self, g):
        k = g[0]
        if k == "cz_if":
            a, b, m = g[1:]
            self.counts["cx"] += 1
            self.counts["h"] += 2
            self.counts["cond"] += 1
            qs = (a, b, m)
            self.wires.update((a, b))
            self._dep(qs, False)
            return
        if k == "x_if":
            q, m = g[1:]
            self.counts["x"] += 1
            self.counts["cond"] += 1
            self.wires.add(q)
            self._dep((q, m) if q != m else (q,), False)
            return
        qs = g[1:]
        self.counts[k] += 1
        self.wires.update(qs)
        self._dep(qs, k in T_GATES, self.meas_latency if k == "measz" else 1)

    def add_ops(self, ops):
        for op in ops:
            for g in lower(op):
                self.add(g)

    def summary(self):
        c = self.counts
        clifford_1q = c["h"] + c["s"] + c["sdg"] + c["x"] + c["z"]
        return {
            "width": len(self.wires),
            "cx": c["cx"],
            "t": c["t"] + c["tdg"],
            "clifford_1q": clifford_1q,
            "measurements": c["measz"],
            "gates": c["cx"] + c["t"] + c["tdg"] + clifford_1q,
            "t_depth": max(self.td.values()) if self.td else 0,
            "depth": max(self.dp.values()) if self.dp else 0,
        }
