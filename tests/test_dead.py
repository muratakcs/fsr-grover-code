"""Proposition (output liveness): the compiler's liveness analysis removes
exactly sum_u delta_u nonlinear feedback writes, where delta_u is the number of
clocks a value written to target u needs to reach a cell read by the output.

  ring rotated towards higher indices (Trivium, Kreyvium):
      delta_u = min{d >= 1 : (u + d) mod N in R_out}
  registers shifted towards lower indices, target at 0 (Grain v1, Grain-128):
      delta = n - max(R_out of that register)

Grain-128AEAD uses every second pre-output bit, so the closed form does not
apply; its dead set is reported from the same analysis."""
import os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from qfsr.programs import PROGRAMS, COMPARISON_PROGRAMS, IV_BITS, dead_writes

TRIV_ROUT = {65, 92, 161, 176, 242, 287}       # cells read by the output (zero-based)


def ring_delta(U, Rout, N=288):
    return {u: min(d for d in range(1, N + 1) if (u + d) % N in Rout) for u in U}


ANALYTIC = {
    "trivium": sum(ring_delta([92, 176, 287], TRIV_ROUT).values()),
    "kreyvium": sum(ring_delta([92, 176, 287], TRIV_ROUT).values()),
    "grainv1": 80 - 63,       # NFSR feedback is nonlinear; output reads up to b_63
    "grain128": 128 - 95,     # output reads up to b_95
}

if __name__ == "__main__":
    print("Trivium/Kreyvium delta_u:", ring_delta([92, 176, 287], TRIV_ROUT))
    for name, P in {**PROGRAMS, **COMPARISON_PROGRAMS}.items():
        prog = P()
        for seed in range(3):
            rng = random.Random(f"{name}-{seed}")
            iv = [rng.randrange(2) for _ in range(IV_BITS[name])]
            dead, st = dead_writes(prog, iv)
            if name in ANALYTIC:
                assert st["dead_nonlinear_writes"] == ANALYTIC[name], (name, st)
        clocks = sorted({t for t, j, k in dead})
        print(f"{name:16s}: {st['dead_nonlinear_writes']} dead nonlinear and "
              f"{st['dead_writes'] - st['dead_nonlinear_writes']} dead linear writes in clocks "
              f"{clocks[0]}..{clocks[-1]} (last output clock {prog.out_clocks[-1]})"
              + (f"; analytic {ANALYTIC[name]} - OK" if name in ANALYTIC else ""))
