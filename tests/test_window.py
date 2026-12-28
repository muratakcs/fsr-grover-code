"""Proposition 3 (hoisting window).

Structural check: the analytic window is exactly the largest window for which
the compiler's no-intervening-write rule hoists every AND gate of a batch
(window + 1 fails).

Semantic check: hoisting every AND gate of a batch to its start regardless of
that rule gives correct outputs and valid measured uncomputations for batches
of B* clocks, but not for batches of B* + 1 clocks (random keys and IVs), so
for these ciphers the window is also the largest one for which the
hoist-everything schedule is correct.
"""
import os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from experiments import ALL_PROGRAMS, BMAX, IV_BITS, designs, instance, keystream, resolve
from qfsr import compiler as C
from qfsr.compiler import compile_iteration
from qfsr.sim import classical_run

_job = C.Compiler.job


def _forced_job(self, targets, poly, hoist, main, written, bidx):
    # an empty `written` set makes every AND gate of the batch hoistable
    return _job(self, targets, poly, hoist, main, set(), bidx)


def forced_failures(name, B, trials=10, seed=5):
    prog = ALL_PROGRAMS[name]()
    k, rng, bad = prog.key_bits, random.Random(seed), 0
    C.Compiler.job = _forced_job
    try:
        for _ in range(trials):
            key = [rng.randrange(2) for _ in range(k)]
            iv = [rng.randrange(2) for _ in range(IV_BITS[name])]
            z = keystream(name, key, iv, len(prog.out_clocks))
            c = compile_iteration(prog, iv, z, **resolve(prog, dict(designs(name)["S6"], batch=B)))
            bits = bytearray(c.nwires)
            bits[:k] = bytes(key)
            try:
                classical_run(c.F, bits)
                bad += [bits[w] for w in c.outputs] != z
            except AssertionError:          # invalid measured uncomputation
                bad += 1
    finally:
        C.Compiler.job = _job
    return bad

def analytic(name):
    if name in ("trivium", "kreyvium"):          # ring of 288 cells, rotated right
        R, U = [90, 91, 174, 175, 285, 286], [92, 176, 287]
        return min((r - u) % 288 for r in R for u in U if (r - u) % 288)
    n, rmax = {"grainv1": (80, 64), "grain128": (128, 95), "grain128aead": (128, 95),
               "grain128aead_r2": (128, 95)}[name]
    return n - rmax                               # rotated left, new bit enters at n-1

def full(name, B):
    prog, key, iv, z = instance(name)
    c = compile_iteration(prog, iv, z, **resolve(prog, dict(designs(name)["S6"], batch=B)))
    return sum(c.hoisted_per_batch) == sum(c.ands_per_batch)

if __name__ == "__main__":
    for name in BMAX:
        a = analytic(name)
        assert a == BMAX[name] and full(name, a) and not full(name, a + 1), name
        ok_b, bad_b1 = forced_failures(name, a), forced_failures(name, a + 1)
        assert ok_b == 0 and bad_b1 > 0, (name, ok_b, bad_b1)
        print(f"{name:16s}: analytic window {a} is tight for the no-intervening-write rule; "
              f"forced hoisting fails in 0/10 runs at B*={a} and {bad_b1}/10 at B*+1")
