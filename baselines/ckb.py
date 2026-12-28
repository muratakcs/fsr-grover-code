"""Faithful reconstruction of the Trivium Grover oracle of Chakraborty, Islam
and Baksi from their public code (github.com/sumanta1009/Trivium_Grover).

`key_gen2`, `rev_key_gen2`, `my_oracle` and `diffuser` are downloaded from
that repository at run time and executed verbatim.  The only adaptation for the full 80-bit search is
the key copy, which in their small-key notebooks targets qr[36+i]; for n = 80
it targets qr[i].  The resulting circuit is lowered with the same Qiskit
settings as our own designs and measured with qfsr.circuit.Metrics.
"""
import io, json, os, sys, urllib.request, zipfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from qiskit import QuantumCircuit, QuantumRegister, transpile
from qfsr.circuit import Metrics

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "_cib_cells.py")
NOTEBOOK = "Trivium_Grover_3qK_1152_Qiskit2.5.2_3KS_transpiled.ipynb"


def cib_source():
    """Download the CIB notebook (the repository carries no licence, so its code
    is not redistributed here) and return cells 4-6 verbatim."""
    if not os.path.exists(CACHE):
        data = urllib.request.urlopen("https://codeload.github.com/sumanta1009/Trivium_Grover/zip/HEAD").read()
        z = zipfile.ZipFile(io.BytesIO(data))
        name = next(n for n in z.namelist() if n.endswith(NOTEBOOK))
        nb = json.loads(z.read(name))
        src = "\n\n".join("".join(nb["cells"][i]["source"]) for i in (4, 5, 6))
        open(CACHE, "w").write(src)
    return open(CACHE).read()


BASIS = ["x", "z", "h", "s", "sdg", "t", "tdg", "cx"]


def build(n=80, x=10, rnd=1152, iv_bits=None, ks_bits=None, with_diffuser=True):
    g = {"QuantumCircuit": QuantumCircuit}
    src = cib_source()
    src = src.replace("qc.cx(r_key[i], qr[36+i])", "qc.cx(r_key[i], qr[i])")   # full-key adaptation
    exec(src, g)
    qr = QuantumRegister(288, "s"); t = QuantumRegister(3, "t"); z = QuantumRegister(n + x, "z")
    r_key = QuantumRegister(n, "k"); r_output = QuantumRegister(1, "o")
    rev_ks = QuantumRegister(n + x, "c"); r_ancilla = QuantumRegister(n + x, "a")
    g.update(qr=qr, t=t, z=z)
    qc = QuantumCircuit(qr, t, z, r_key, rev_ks, r_ancilla, r_output)
    iv_bits = iv_bits or [0] * 80
    ks_bits = ks_bits or [0] * (n + x)
    for i, b in enumerate(ks_bits):            # known keystream loaded as in their notebook
        if b:
            qc.x(rev_ks[i])
    for i, b in enumerate(iv_bits):
        if b:
            qc.x(qr[93 + i])
    for q in (285, 286, 287):
        qc.x(qr[q])
    qc.x(r_output); qc.h(r_output)
    g["my_oracle"](qc, r_key, r_ancilla, rev_ks, z, r_output, n, rnd, x)
    if with_diffuser:
        qc.append(g["diffuser"](n), r_key)
    return qc


def evaluate_classically(n=80, x=10, rnd=1152, key=None, iv=None):
    """Run only their forward evaluator on basis inputs (X/CX/CCX/SWAP)."""
    g = {"QuantumCircuit": QuantumCircuit}
    exec(cib_source(), g)
    qr = QuantumRegister(288, "s"); t = QuantumRegister(3, "t"); z = QuantumRegister(n + x, "z")
    g.update(qr=qr, t=t, z=z)
    qc = QuantumCircuit(qr, t, z)
    for i in range(80):
        if key[i]: qc.x(qr[i])
        if iv[i]: qc.x(qr[93 + i])
    for q in (285, 286, 287): qc.x(qr[q])
    g["key_gen2"](qc, qr, rnd, n + x)
    bits = [0] * qc.num_qubits
    for inst in qc.data:
        q = [qc.find_bit(b).index for b in inst.qubits]
        nm = inst.operation.name
        if nm == "x": bits[q[0]] ^= 1
        elif nm == "cx": bits[q[1]] ^= bits[q[0]]
        elif nm == "ccx": bits[q[2]] ^= bits[q[0]] & bits[q[1]]
        elif nm == "swap": bits[q[0]], bits[q[1]] = bits[q[1]], bits[q[0]]
        else: raise ValueError(nm)
    return [bits[qc.find_bit(z[i]).index] for i in range(n + x)]


def measure(qc):
    low = transpile(qc, basis_gates=BASIS, optimization_level=0)
    m = Metrics()
    for inst in low.data:
        nm = inst.operation.name
        if nm == "barrier":
            continue
        qs = tuple(low.find_bit(b).index for b in inst.qubits)
        assert nm in BASIS, nm
        m.add((nm,) + qs)
    s = m.summary()
    s["allocated"] = qc.num_qubits
    return s


if __name__ == "__main__":
    import random
    from qfsr.ciphers import trivium
    rng = random.Random(3)
    for _ in range(3):
        k = [rng.randrange(2) for _ in range(80)]; v = [rng.randrange(2) for _ in range(80)]
        assert evaluate_classically(key=k, iv=v) == trivium(k, v, 90)
    print("reconstructed evaluator reproduces the Trivium keystream (3 random key/IV pairs)")
    res = {}
    for nm, diff in (("oracle", False), ("iteration", True)):
        qc = build(with_diffuser=diff)
        res[nm] = measure(qc)
        print(nm, res[nm])
    json.dump(res, open(os.path.join(HERE, "..", "results", "ckb_baseline.json"), "w"), indent=1)
