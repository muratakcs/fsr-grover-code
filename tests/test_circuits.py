"""Quantum-level verification.

1. Gadgets: the AND (T-depth 1 and 2), its measurement-based uncomputation
   and the 7-T Toffoli are checked exactly on all basis inputs with random
   amplitudes (both measurement outcomes are exercised).
2. Diffusion: for k = 6 key qubits the lowered diffusion operator (all three
   multi-controlled syntheses) equals 2|s><s| - I up to global phase and
   leaves its ancillas clean.
3. Khattar-Gidney MCX blocks (exhaustive for 3..10 controls).
4. Full-size oracles: the complete lowered F . M . F^-1 of every cipher and of
   several designs is simulated on a superposition of 2^r candidate keys that
   contains the planted key; the planted key must acquire phase -1, all other
   keys phase +1, and all non-key wires must return to |0>.
5. Classical evaluator checks for random keys/IVs (outputs equal the reference
   keystream; F^-1 restores every wire) for every design of experiments.designs.

Usage: python tests/test_circuits.py [--quick] [cipher ...]
  --quick  full-size coherent check of design S6 only
"""
import math, os, random, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from qfsr.circuit import lower_and1, lower_and2, lower_unand, lower_ccx
from qfsr.sim import SparseState, classical_run
from qfsr.compiler import Compiler, compile_iteration
from qfsr.programs import PROGRAMS, IV_BITS, COMPARISON_PROGRAMS
ALL = {**PROGRAMS, **COMPARISON_PROGRAMS}
from qfsr.ciphers import keystream
from experiments import resolve


def rand_state(nq, basis, rng):
    amps = {b: complex(rng.gauss(0, 1), rng.gauss(0, 1)) for b in basis}
    n = math.sqrt(sum(abs(v) ** 2 for v in amps.values()))
    return {b: v / n for b, v in amps.items()}


def close(a, b, phase_free=False, tol=1e-9):
    keys = set(a) | set(b)
    ph = 1
    if phase_free:
        k0 = max(keys, key=lambda s: abs(b.get(s, 0)))
        ph = a.get(k0, 0) / b[k0]
        if abs(abs(ph) - 1) > 1e-6:
            return False
    return all(abs(a.get(s, 0) - ph * b.get(s, 0)) < tol for s in keys)


def test_gadgets(rng):
    a, b, t, u = 0, 1, 2, 3
    for name, gates in (("and2", lower_and2(a, b, t)), ("and1", lower_and1(a, b, t, u))):
        init = rand_state(4, [0, 1, 2, 3], rng)            # a,b arbitrary; t = u = 0
        st = SparseState(init)
        for g in gates:
            st.apply(g)
        want = {s | (((s & 1) & (s >> 1)) << 2): v for s, v in init.items()}
        assert close(st.a, want), name
        for trial in range(8):                               # uncompute, both outcomes
            s2 = SparseState(dict(st.a), seed=trial)
            for g in lower_unand(a, b, t):
                s2.apply(g)
            assert close(s2.a, init), "unand"
    init = rand_state(3, range(8), rng)
    st = SparseState(init)
    for g in lower_ccx(0, 1, 2):
        st.apply(g)
    want = {s ^ ((s & 1) & (s >> 1)) << 2: v for s, v in init.items()}
    assert close(st.a, want), "ccx"
    print("gadgets: AND (T-depth 1 and 2), measurement uncompute, Toffoli exact")


def test_diffusion(rng, k=6):
    from qfsr.programs import Program
    for marker in ("andtree", "tree", "kg"):
        for kind in ("and2", "and1"):
            prog = Program("toy", k, {}, {}, None, 0, [], None, False, "L")
            c = Compiler(prog, [], marker=marker, and_kind=kind, aux_pool=1 if kind == "and1" else 0)
            D = c.build_diffusion()
            init = rand_state(k, range(2 ** k), rng)
            st = SparseState(init, seed=3)
            st.run_ops(D)
            mean = sum(init.values()) / 2 ** k
            want = {s: 2 * mean - init[s] for s in range(2 ** k)}
            assert close(st.a, want, phase_free=True), (marker, kind)
    print(f"diffusion (k={k}): andtree/tree/kg syntheses equal 2|s><s|-I")


def test_kg_mcx(rng):
    """Qiskit's Khattar-Gidney MCX (as lowered here) on all control patterns,
    phase target |->, clean ancillas: phase -1 exactly on the all-ones input."""
    from qfsr.kg import kg_mcx_gates
    for n in range(3, 11):
        tgt, a1, a2 = n, n + 1, n + 2
        init = rand_state(n, range(2 ** n), rng)
        st = SparseState(init)
        for g in [("x", tgt), ("h", tgt)] + kg_mcx_gates(list(range(n)), tgt, a1, a2) + [("h", tgt), ("x", tgt)]:
            st.apply(g)
        want = {s: (-v if s == 2 ** n - 1 else v) for s, v in init.items()}
        assert close(st.a, want, phase_free=True), n
    print("Khattar-Gidney MCX (3..10 controls): exact phase oracle, ancillas clean")


def test_full_oracle(name, cfg, rng, r=4):
    tag = cfg.get("tag", "")
    if cfg.get("marker") == "kg":
        # The relative-phase gates of the Khattar-Gidney synthesis create
        # exponentially many intermediate branches in the sparse simulator.
        # F and F^-1 do not depend on the marker, so the full-size check uses the
        # AND-tree marker; the KG blocks are verified by test_kg_mcx/test_diffusion.
        cfg = dict(cfg, marker="andtree")
        tag += " (evaluator; AND-tree marker)"
    prog = ALL[name]()
    k = prog.key_bits
    key = [rng.randrange(2) for _ in range(k)]
    iv = [rng.randrange(2) for _ in range(IV_BITS[name])]
    z = keystream(name, key, iv, len(prog.out_clocks))
    c = compile_iteration(prog, iv, z, **resolve(prog, cfg))
    free = rng.sample(range(k), r)
    base = sum(b << i for i, b in enumerate(key))
    init = {}
    for m in range(2 ** r):
        s = base
        for j, q in enumerate(free):
            if (m >> j) & 1:
                s ^= 1 << q
        init[s] = 1 / math.sqrt(2 ** r)
    st = SparseState(init, seed=rng.randrange(10 ** 6))
    t0 = time.time()
    for part in (c.F, c.M, c.Finv):
        st.run_ops(part)
    want = {s: (-v if s == base else v) for s, v in init.items()}
    assert close(st.a, want, phase_free=True), (name, cfg)
    print(f"  {name:13s} {tag}: phase on planted key OK, ancillas clean "
          f"({len(st.outcomes)} mid-circuit measurements, {time.time() - t0:.0f}s)")


def test_classical(designs, rng, trials=2, names=None):
    for name in names or PROGRAMS:
        prog = ALL[name]()
        k = prog.key_bits
        for tag, cfg in designs(name).items():
            for _ in range(trials):
                key = [rng.randrange(2) for _ in range(k)]
                iv = [rng.randrange(2) for _ in range(IV_BITS[name])]
                z = keystream(name, key, iv, len(prog.out_clocks))
                c = compile_iteration(prog, iv, z, **resolve(prog, cfg))
                bits = bytearray(c.nwires)
                bits[:k] = bytes(key)
                classical_run(c.F, bits)
                assert [bits[w] for w in c.outputs] == z, (name, tag)
                classical_run(c.Finv, bits)
                assert list(bits[:k]) == key and not any(bits[k:]), (name, tag)
        print(f"  {name:13s}: {len(designs(name))} designs x {trials} random key/IV pairs OK")


if __name__ == "__main__":
    from experiments import designs
    rng = random.Random(2026)
    quick = "--quick" in sys.argv
    names = [a for a in sys.argv[1:] if a in ALL] or list(PROGRAMS)
    if names == list(PROGRAMS):
        test_gadgets(rng)
        test_diffusion(rng)
        test_kg_mcx(rng)
    print("classical evaluator checks:")
    test_classical(designs, rng, names=names)
    print("full-size coherent oracle checks (lowered Clifford+T with measurements):")
    for name in names:
        ds = designs(name)
        for tag in (["S6"] if quick else ["S0", "S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "Wa", "Wb"]):
            cfg = dict(ds[tag])
            cfg["tag"] = tag
            test_full_oracle(name, cfg, rng)
