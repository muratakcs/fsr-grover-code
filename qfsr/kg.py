"""Qiskit's two-clean-ancilla Khattar-Gidney MCX (synth_mcx_2_clean_kg24),
lowered to Clifford+T by transpile(..., optimization_level=0)."""
from functools import lru_cache

BASIS = ["id", "x", "y", "z", "h", "s", "sdg", "t", "tdg", "cx"]


@lru_cache(maxsize=None)
def _template(n):
    from qiskit import transpile
    from qiskit.synthesis import synth_mcx_2_clean_kg24
    qc = synth_mcx_2_clean_kg24(n)
    low = transpile(qc, basis_gates=BASIS, optimization_level=0)
    gates = []
    for inst in low.data:
        name = inst.operation.name
        qs = tuple(low.find_bit(q).index for q in inst.qubits)
        if name == "id":
            continue
        if name == "y":            # Y = i X Z (global phase irrelevant)
            gates += [("z", qs[0]), ("x", qs[0])]
            continue
        gates.append((name,) + qs)
    return tuple(gates)


def kg_mcx_gates(ctrls, tgt, a1, a2):
    n = len(ctrls)
    wmap = list(ctrls) + [tgt, a1, a2]
    return [(g[0],) + tuple(wmap[q] for q in g[1:]) for g in _template(n)]
