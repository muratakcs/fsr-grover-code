"""Cross-check every reported design with Qiskit's own resource functions and
export selected circuits as OpenQASM 3.

For each program and design, the lowered iteration is converted into a
qiskit.QuantumCircuit (qfsr.qiskit_export.to_qiskit) and its width, CX count,
T count, single-qubit Clifford count, measurements, total gates, T-depth and
full depth are recomputed with Qiskit (count_ops of the circuit and of every
if_else block, DAG idle wires, QuantumCircuit.depth with and without a T
filter).  The results are compared field by field with qfsr.circuit.Metrics.

Usage: python qiskit_check.py [--qasm] [--roundtrip]
  --qasm       also write results/qasm/<cipher>_<design>.qasm.gz for the
               designs of Table 'designs'
  --roundtrip  parse the written Trivium min-width file back with
               qiskit.qasm3.loads and recount (slow: ~5 minutes)
"""
import gzip, json, os, sys, time

from experiments import designs, instance, resolve, RES
from qfsr.programs import PROGRAMS, COMPARISON_PROGRAMS
from qfsr.compiler import compile_iteration
from qfsr.circuit import Metrics
from qfsr.qiskit_export import to_qiskit, qiskit_metrics, to_qasm3

KEYS = ("width", "cx", "t", "clifford_1q", "measurements", "gates", "t_depth", "depth")
TAGS = ("S0", "S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "P", "Wa", "Wb")
EXPORT = ("S0", "P", "Wa", "Wb", "S7", "S8")


def check(name, tag, qasm_dir=None):
    prog, key, iv, z = instance(name)
    c = compile_iteration(prog, iv, z, **resolve(prog, designs(name)[tag]))
    parts = (c.F, c.M, c.Finv, c.D)
    m = Metrics()
    for p in parts:
        m.add_ops(p)
    ours = m.summary()
    qc = to_qiskit(parts, c.nwires, name=f"{name}_{tag}")
    theirs = qiskit_metrics(qc)
    diff = {k: (ours[k], theirs[k]) for k in KEYS if ours[k] != theirs[k]}
    if qasm_dir and tag in EXPORT:
        path = os.path.join(qasm_dir, f"{name}_{tag}.qasm.gz")
        with gzip.open(path, "wt") as f:
            f.write(to_qasm3(qc))
    return ours, theirs, diff


def roundtrip(path):
    from qiskit import qasm3
    with gzip.open(path, "rt") as f:
        qc = qasm3.loads(f.read())
    return qiskit_metrics(qc)


if __name__ == "__main__":
    qasm_dir = os.path.join(RES, "qasm") if "--qasm" in sys.argv else None
    if qasm_dir:
        os.makedirs(qasm_dir, exist_ok=True)
    out, n, bad = {}, 0, 0
    for name in list(PROGRAMS) + list(COMPARISON_PROGRAMS):
        out[name] = {}
        for tag in TAGS:
            t0 = time.time()
            ours, theirs, diff = check(name, tag, qasm_dir)
            out[name][tag] = {"ours": ours, "qiskit": theirs, "match": not diff}
            n += 1
            bad += bool(diff)
            print(f"{name:16s} {tag:3s} {'match' if not diff else 'DIFF ' + str(diff)} "
                  f"({time.time() - t0:.1f}s)", flush=True)
    out["summary"] = {"designs": n, "mismatches": bad, "fields": list(KEYS)}
    if "--roundtrip" in sys.argv:
        p = os.path.join(qasm_dir or os.path.join(RES, "qasm"), "trivium_Wa.qasm.gz")
        t0 = time.time()
        rt = roundtrip(p)
        out["roundtrip"] = {"file": os.path.basename(p), "qiskit_after_parse": rt,
                            "match": all(rt[k] == out["trivium"]["Wa"]["qiskit"][k] for k in KEYS)}
        print("round trip", out["roundtrip"]["match"], f"({time.time() - t0:.0f}s)", flush=True)
    json.dump(out, open(os.path.join(RES, "qiskit_check.json"), "w"), indent=1)
    print(f"{n} designs checked, {bad} mismatches")
