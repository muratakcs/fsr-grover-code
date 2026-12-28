"""End-to-end Grover key search in Qiskit Aer on full-round ciphers.

r key bits are unknown, the other k-r bits are known.  The oracle F^-1 M F is
the compiled full-size oracle of a design (full initialisation, l = k+10
keystream bits); diffusion acts on the r unknown key wires.  The circuit is
exported with qfsr.qiskit_export and simulated with Aer's matrix-product-state
method, including every mid-circuit measurement and classically controlled
correction.  Because the corrections make the final state independent of the
measurement outcomes, one shot with `save_probabilities_dict` gives the exact
output distribution on the unknown key wires; we repeat it with several seeds
and compare with the ideal Grover probability sin^2((2t+1) theta).

Before simulating, the script checks with the classical cipher model that
exactly one of the 2^r candidates (the planted key) produces the observed
keystream z*, so that the search has a unique solution.

Usage: python aer_grover.py [cipher] [design] [r] [seeds]
       python aer_grover.py --table      (writes tables/aer.tex under experiments.PAPER)
       python aer_grover.py --unique     (re-checks uniqueness for all stored runs)
"""
import glob, json, math, os, random, sys, time

from experiments import designs, instance, resolve, keystream, RES, PAPER, NAMES, fmt
from qfsr.compiler import compile_iteration
from qfsr.programs import PROGRAMS
from qfsr.qiskit_export import to_qiskit


def phase_and_tree(ws, fresh):
    """(-1)^{prod ws} with logical ANDs, a final CZ and measured uncomputation."""
    if len(ws) == 1:
        return [("z", ws[0])]
    if len(ws) == 2:
        return [("cz", ws[0], ws[1])]
    ops, made = [], []

    def prod(xs):
        if len(xs) == 1:
            return xs[0]
        h = len(xs) // 2
        a, b = prod(xs[:h]), prod(xs[h:])
        p = fresh()
        ops.append(("and", a, b, p, None))
        made.append((a, b, p))
        return p

    h = len(ws) // 2
    a, b = prod(ws[:h]), prod(ws[h:])
    ops.append(("cz", a, b))
    for a, b, p in reversed(made):
        ops.append(("unand", a, b, p, None))
    return ops


def reduced_diffusion(unknown, fresh):
    return ([("h", q) for q in unknown] + [("x", q) for q in unknown] +
            phase_and_tree(list(unknown), fresh) +
            [("x", q) for q in unknown] + [("h", q) for q in unknown])


def matching_candidates(cipher, unknown):
    """Number of the 2^r keys that agree with the planted key outside `unknown`
    and reproduce its l = k+10 keystream bits (classical model)."""
    prog, key, iv, z = instance(cipher)
    n = len(prog.out_clocks)
    hits = []
    for v in range(2 ** len(unknown)):
        cand = list(key)
        for j, q in enumerate(unknown):
            cand[q] = (v >> j) & 1
        if keystream(cipher, cand, iv, n) == z:
            hits.append(v)
    return hits


def run(cipher="trivium", tag="Wa", r=3, seeds=(1, 2, 3), key_seed=7):
    from qiskit_aer import AerSimulator
    prog, key, iv, z = instance(cipher)
    k = prog.key_bits
    rng = random.Random(f"{cipher}-{r}-{key_seed}")
    unknown = sorted(rng.sample(range(k), r))
    hits = matching_candidates(cipher, unknown)
    assert len(hits) == 1, f"{len(hits)} of the 2^{r} candidates match z*"
    c = compile_iteration(prog, iv, z, **resolve(prog, designs(cipher)[tag]))
    extra = [c.nwires]

    def fresh():
        w = extra[0]
        extra[0] += 1
        return w

    D = reduced_diffusion(unknown, fresh)
    t = math.floor(math.pi / 4 * math.sqrt(2 ** r))
    prep = [("x", i) for i in range(k) if key[i] and i not in unknown] + [("h", q) for q in unknown]
    parts = [prep] + [part for _ in range(t) for part in (c.F, c.M, c.Finv, D)]
    qc = to_qiskit(parts, extra[0], name=f"grover_{cipher}_{tag}_r{r}", merge_corrections=True)
    del parts, c
    qc.save_probabilities_dict([qc.qubits[q] for q in unknown], label="p")
    secret = "".join(str(key[q]) for q in reversed(unknown))  # Qiskit bit order
    theta = math.asin(2 ** (-r / 2))
    ideal = math.sin((2 * t + 1) * theta) ** 2
    sim = AerSimulator(method="matrix_product_state")
    runs = []
    for seed in seeds:
        t0 = time.time()
        res = sim.run(qc, shots=1, seed_simulator=seed).result()
        p = res.data(0)["p"]
        p = {format(int(kk, 16) if isinstance(kk, str) and kk.startswith("0x") else int(kk), f"0{r}b"): v
             for kk, v in p.items()}
        runs.append({"seed": seed, "p_secret": p.get(secret, 0.0), "seconds": time.time() - t0,
                     "dist": p})
        print(f"{cipher} {tag} r={r} t={t} seed={seed}: P(secret)={p.get(secret, 0):.6f} "
              f"(ideal {ideal:.6f}) in {time.time() - t0:.0f}s", flush=True)
    return {"cipher": cipher, "design": tag, "r": r, "iterations": t, "unknown_positions": unknown,
            "matching_candidates": len(hits), "secret_bits": secret, "ideal": ideal, "qubits": qc.num_qubits,
            "ops": sum(qc.count_ops().values()), "measurements": qc.count_ops().get("measure", 0),
            "runs": runs}


def write_table():
    """LaTeX rows for the paper from results/aer/*.json."""
    lab = {"S0": "Reference S0", "Wa": "Narrow (Wa)", "S7": "Garbage-free", "S8": "Min.\\ $T$-depth"}
    corder = list(PROGRAMS)
    rows = []
    for f in sorted(glob.glob(os.path.join(RES, "aer", "*.json"))):
        o = json.load(open(f))
        ps = [x["p_secret"] for x in o["runs"]]
        secs = [x["seconds"] for x in o["runs"]]
        rows.append((corder.index(o["cipher"]), ["S0", "Wa", "S7", "S8"].index(o["design"]), o["r"],
                     f"{NAMES[o['cipher']]} & {lab[o['design']]} & {o['r']} & {o['iterations']} & "
                     f"{fmt(o['qubits'])} & {fmt(o['measurements'])} & {len(ps)} & "
                     f"{min(ps):.6f} & {o['ideal']:.6f} & "
                     f"{max(abs(x - o['ideal']) for x in ps):.0e} & {round(sum(secs) / len(secs))}\\\\"))
    rows.sort()
    open(os.path.join(PAPER, "tables", "aer.tex"), "w").write("\n".join(r[3] for r in rows) + "\n")
    print("\n".join(r[3] for r in rows))


def check_unique():
    """Re-check, for every stored run, that only the planted key among the 2^r
    candidates reproduces z*; stores the count in the run record."""
    d = os.path.join(RES, "aer")
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".json"):
            continue
        rec = json.load(open(os.path.join(d, fn)))
        hits = matching_candidates(rec["cipher"], rec["unknown_positions"])
        _, key, _, _ = instance(rec["cipher"])
        planted = sum(key[q] << j for j, q in enumerate(rec["unknown_positions"]))
        ok = hits == [planted]
        rec["matching_candidates"] = len(hits)
        json.dump(rec, open(os.path.join(d, fn), "w"), indent=1)
        print(f"{fn:28s} r={rec['r']}: {len(hits)} of {2 ** rec['r']} candidates match z*"
              f" ({'planted key only' if ok else 'CHECK FAILED'})")


if __name__ == "__main__":
    if "--table" in sys.argv:
        write_table()
    elif "--unique" in sys.argv:
        check_unique()
    else:
        cipher = sys.argv[1] if len(sys.argv) > 1 else "trivium"
        tag = sys.argv[2] if len(sys.argv) > 2 else "Wa"
        r = int(sys.argv[3]) if len(sys.argv) > 3 else 3
        nseeds = int(sys.argv[4]) if len(sys.argv) > 4 else 3
        out = run(cipher, tag, r, seeds=tuple(range(1, nseeds + 1)))
        os.makedirs(os.path.join(RES, "aer"), exist_ok=True)
        json.dump(out, open(os.path.join(RES, "aer", f"{cipher}_{tag}_r{r}.json"), "w"), indent=1)
