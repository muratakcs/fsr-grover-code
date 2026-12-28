"""Export compiled Grover iterations to Qiskit and OpenQASM 3.

`to_qiskit` turns the lowered gate list of a compiled iteration into a
`qiskit.QuantumCircuit` over the basis {H, S, S^dg, T, T^dg, X, Z, CX} with
mid-circuit measurements and `if_test` blocks for the classically controlled
corrections of the measured uncomputation:

    ('measz', t)        -> measure q[t] into its classical bit
    ('cz_if', a, b, t)  -> if (bit of t == 1) { h b; cx a, b; h b }
    ('x_if', q, t)      -> if (bit of t == 1) { x q }

`qiskit_metrics` recomputes the resource figures with Qiskit's own functions
(`count_ops` of the circuit and of every control-flow block, idle wires of the
DAG, `QuantumCircuit.depth` with and without a T-gate filter), so that the
counts in the paper do not rest on qfsr.circuit.Metrics alone.
"""
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import CircuitInstruction, IfElseOp, Measure
from qiskit.circuit.library import (CXGate, HGate, SdgGate, SGate, TdgGate, TGate,
                                    XGate, ZGate)
from qiskit.converters import circuit_to_dag

from .circuit import lower

_GATES = {"h": HGate(), "x": XGate(), "z": ZGate(), "s": SGate(), "sdg": SdgGate(),
          "t": TGate(), "tdg": TdgGate(), "cx": CXGate()}
_MEASURE = Measure()


def lowered_gates(parts):
    for ops in parts:
        for op in ops:
            yield from lower(op)


def to_qiskit(parts, nwires, name="grover_iteration", extra_qubits=0, merge_corrections=False):
    """Build a QuantumCircuit from lists of logical operations (F, M, F^-1, D).

    With merge_corrections=True the conditional CZ and the conditional X that
    follow one measurement are placed in a single if_test block (the same
    operation; used for the memory-bound Aer runs, not for the counts)."""
    gates = list(lowered_gates(parts))
    if merge_corrections:
        merged, i = [], 0
        while i < len(gates):
            g = gates[i]
            if (g[0] == "cz_if" and i + 1 < len(gates) and gates[i + 1][0] == "x_if"
                    and gates[i + 1][2] == g[3]):
                merged.append(("czx_if", g[1], g[2], gates[i + 1][1], g[3]))
                i += 2
            else:
                merged.append(g)
                i += 1
        gates = merged
    measured = sorted({g[1] for g in gates if g[0] == "measz"})
    q = QuantumRegister(nwires + extra_qubits, "q")
    regs = [q]
    cbit = {}
    if measured:
        c = ClassicalRegister(len(measured), "m")
        regs.append(c)
        cbit = {w: c[i] for i, w in enumerate(measured)}
    qc = QuantumCircuit(*regs, name=name)
    app = qc._append
    for g in gates:
        k = g[0]
        if k in _GATES:
            app(CircuitInstruction(_GATES[k], tuple(q[i] for i in g[1:])))
        elif k == "measz":
            app(CircuitInstruction(_MEASURE, (q[g[1]],), (cbit[g[1]],)))
        elif k == "cz_if":
            a, b, m = g[1:]
            body = QuantumCircuit([q[a], q[b], cbit[m]])
            body.h(q[b]); body.cx(q[a], q[b]); body.h(q[b])
            app(CircuitInstruction(IfElseOp((cbit[m], 1), body), (q[a], q[b]), (cbit[m],)))
        elif k == "czx_if":
            a, b, qq, m = g[1:]
            body = QuantumCircuit([q[a], q[b], q[qq], cbit[m]])
            body.h(q[b]); body.cx(q[a], q[b]); body.h(q[b]); body.x(q[qq])
            app(CircuitInstruction(IfElseOp((cbit[m], 1), body), (q[a], q[b], q[qq]), (cbit[m],)))
        elif k == "x_if":
            qq, m = g[1:]
            body = QuantumCircuit([q[qq], cbit[m]])
            body.x(q[qq])
            app(CircuitInstruction(IfElseOp((cbit[m], 1), body), (q[qq],), (cbit[m],)))
        else:
            raise ValueError(g)
    return qc


def _count(qc, acc):
    for name, n in qc.count_ops().items():
        if name == "if_else":
            continue
        acc[name] = acc.get(name, 0) + n
    for inst in qc.data:
        if inst.operation.name == "if_else":
            for block in inst.operation.blocks:
                if block is not None:
                    _count(block, acc)
    return acc


def qiskit_metrics(qc):
    """Resource figures computed with Qiskit's own functions."""
    ops = _count(qc, {})
    dag = circuit_to_dag(qc)
    idle = {w for w in dag.idle_wires() if w in set(qc.qubits)}
    one_q = sum(ops.get(n, 0) for n in ("h", "x", "z", "s", "sdg"))
    t = ops.get("t", 0) + ops.get("tdg", 0)
    return {
        "width": qc.num_qubits - len(idle),
        "cx": ops.get("cx", 0),
        "t": t,
        "clifford_1q": one_q,
        "measurements": ops.get("measure", 0),
        "gates": ops.get("cx", 0) + t + one_q,
        "t_depth": qc.depth(lambda inst: inst.operation.name in ("t", "tdg")),
        "depth": qc.depth(),
    }


def to_qasm3(qc):
    from qiskit import qasm3
    return qasm3.dumps(qc)
